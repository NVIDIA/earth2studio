# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Compare production FCN3 input extraction against an explicit pre-fix revision.

Only the STAC lookup and local asset location are replaced. Both variants execute
real public reader calls, GRIB indexing, selection, decoding, modifiers and xarray
assembly. No network, model, CUDA compute or forecast-output writes are timed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pygrib
import xarray as xr

from earth2studio.data import planetary_computer as current

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "earth2studio/data/planetary_computer.py"


def sha256(path: Path) -> str:
    """Fingerprint an input without retaining the whole GRIB file in memory."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def git_text(*args: str) -> str:
    """Read an explicitly trusted local baseline revision; never execute a shell."""
    return subprocess.check_output(  # noqa: S603
        ["git", "-C", str(ROOT), *args], text=True  # noqa: S607
    )


@contextmanager
def baseline_module(ref: str, directory: Path) -> Iterator[tuple[ModuleType, str]]:
    """Load the original reader verbatim, without patching its indexing logic."""
    text = git_text("show", f"{ref}:{SOURCE}")
    path = directory / "baseline_planetary_computer.py"
    path.write_text(text)
    name = "_grib_indexing_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load baseline reader")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module, sha256(path)
    finally:
        sys.modules.pop(name, None)


def fcn3_variables() -> list[str]:
    """Read FCN3's actual field list without importing or loading the model."""
    tree = ast.parse((ROOT / "earth2studio/models/px/fcn3.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "VARIABLES"
            for target in node.targets
        ):
            names = ast.literal_eval(node.value)
            if isinstance(names, list) and all(isinstance(name, str) for name in names):
                return names
    raise ValueError("FCN3 VARIABLES must be an explicit list of field names")


def local_source(module: ModuleType, grib: Path, cache: Path) -> Any:
    """Route both production readers to the same immutable local GRIB asset."""
    item = SimpleNamespace(
        id="local-fcn3-ifs",
        assets={
            "data": SimpleNamespace(
                href="https://benchmark.blob.core.windows.net/ecmwf/input.grib2",
                media_type="application/x-grib",
            )
        },
    )

    class LocalIFS(module.PlanetaryComputerECMWFOpenDataIFS):
        @property
        def cache(self) -> str:
            return str(cache)

        def _locate_item(self, when: datetime) -> Any:
            return item

        def _local_asset_path(self, href: str, discriminator: str = "") -> Path:
            return grib

        async def _fetch_asset(self, store: Any, plan: Any) -> None:
            raise RuntimeError("The standalone benchmark must never download data")

    return LocalIFS(cache=False, verbose=False)


def requested_subset(
    full: Path, target: Path, names: list[str], when: datetime
) -> dict:
    """Copy requested messages in original byte order, like a range-fetched asset.

    Preparation and fingerprinting are outside all reported benchmark timings.
    Verify serialization against original bytes rather than re-encoding fields.
    """
    surface, levels = set(), set()
    for name in names:
        key, _ = current.PlanetaryComputerECMWFOpenDataIFSLexicon[name]
        short, level_type, level = (
            current.PlanetaryComputerECMWFOpenDataIFS._parse_dataset_key(key)
        )
        if level is None:
            surface.add(short)
        else:
            levels.add(
                (
                    short,
                    current.PlanetaryComputerECMWFOpenDataIFS.PYGRIB_LEVEL_TYPES[
                        level_type
                    ],
                    float(level),
                )
            )
    total = selected = 0
    with (
        pygrib.open(str(full)) as messages,
        full.open("rb") as raw,
        target.open("wb") as output,
    ):
        for message in messages:
            total += 1
            encoded = raw.read(int(message["totalLength"]))
            if encoded != message.tostring():
                raise ValueError(
                    "Input must be a concatenated GRIB file without intervening headers"
                )
            short = message.shortName
            if (
                short in surface
                or (short, message.typeOfLevel, float(message.level)) in levels
            ):
                if message.validDate != when:
                    raise ValueError(
                        f"Requested message valid time differs from --time: {message.validDate}"
                    )
                output.write(encoded)
                selected += 1
        if raw.read(1):
            raise ValueError("Unexpected trailing bytes in GRIB input")
    return {
        "input_messages": total,
        "selected_messages": selected,
        "bytes": target.stat().st_size,
        "sha256": sha256(target),
    }


def measure(
    source: Any, when: datetime, names: list[str]
) -> tuple[float, xr.DataArray]:
    """Time only the public reader call; correctness comparisons happen afterward."""
    start = perf_counter()
    result = source(when, names)
    return perf_counter() - start, result


def index_diagnostic(
    source: Any, when: datetime, names: list[str]
) -> tuple[dict, xr.DataArray]:
    """Count real native opens/closes in a separate, untimed diagnostic pass."""
    native = pygrib.index
    opened, closed = [], []

    class CountedIndex:
        def __init__(self, path: str, *keys: str):
            self.index = native(path, *keys)
            self.keys = keys
            opened.append(keys)

        def select(self, **selection: Any) -> Any:
            return self.index.select(**selection)

        def close(self) -> None:
            closed.append(self.keys)
            self.index.close()

    with patch.object(pygrib, "index", CountedIndex):
        result = source(when, names)
    if len(opened) != len(closed):
        raise RuntimeError("GRIB handles were not all closed")
    return {
        "builds": len(opened),
        "closes": len(closed),
        "key_signatures": dict(Counter(",".join(keys) for keys in opened)),
    }, result


def distribution(samples: list[float]) -> dict:
    """Summarize unprofiled wall times without hiding raw samples."""
    return {
        "samples_s": samples,
        "median_s": statistics.median(samples),
        "mean_s": statistics.mean(samples),
        "stdev_s": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "min_s": min(samples),
        "max_s": max(samples),
        "p05_s": float(np.percentile(samples, 5)),
        "p95_s": float(np.percentile(samples, 95)),
    }


def save(path: Path, result: dict) -> None:
    """Save progress and final raw evidence outside measured sections."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main() -> None:
    """Run paired before/after reader calls on identical FCN3 input fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grib",
        type=Path,
        required=True,
        help="Existing complete ECMWF 0.25-degree analysis GRIB file",
    )
    parser.add_argument(
        "--baseline-ref",
        required=True,
        help="Trusted pre-fix Git commit; its reader is loaded verbatim",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON results, including raw paired samples",
    )
    parser.add_argument("--time", default="2025-01-01T18:00:00")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument(
        "--layout", choices=("whole", "requested-messages", "both"), default="both"
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    grib = args.grib.resolve(strict=True)
    if args.output.resolve() == grib:
        parser.error("--output cannot overwrite the input GRIB file")
    when = datetime.fromisoformat(args.time)
    if when.tzinfo is not None:
        when = when.astimezone(timezone.utc).replace(tzinfo=None)
    names = fcn3_variables()
    result = {
        "status": "running",
        "scope": "Cached FCN3 input reader only: indexing, selection, decoding, modifiers, and xarray assembly. No catalog/network, model loading, GPU inference or forecast output writes.",
        "time": when.isoformat(),
        "variables": names,
        "baseline_ref": args.baseline_ref,
        "baseline_commit": git_text(
            "rev-parse", f"{args.baseline_ref}^{{commit}}"
        ).strip(),
        "candidate_commit": git_text("rev-parse", "HEAD").strip(),
        "candidate_source_sha256": sha256(Path(current.__file__)),
        "benchmark_sha256": sha256(Path(__file__)),
        "input": {
            "path": str(grib),
            "bytes": grib.stat().st_size,
            "sha256": sha256(grib),
        },
        "protocol": {
            "paired_repetitions": args.repetitions,
            "order": "alternating AB/BA",
            "warmup_per_variant_per_layout": 1,
            "cache": "warm OS file cache; fresh request-scoped indexes for each public reader call; input fixture is immutable",
            "source_cache_flag": False,
            "timing": "perf_counter around public reader call; initialization, correctness, counters and result writes excluded",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "xarray", "pygrib", "eccodes")
            },
            "pygrib_eccodes_version": getattr(pygrib, "eccodes_version", "unknown"),
        },
        "layouts": {},
    }
    with tempfile.TemporaryDirectory(prefix="fcn3-grib-indexing-") as temporary:
        directory = Path(temporary)
        subset = directory / "requested-messages.grib2"
        result["requested_subset"] = requested_subset(grib, subset, names, when)
        with baseline_module(args.baseline_ref, directory) as (baseline, baseline_hash):
            result["baseline_source_sha256"] = baseline_hash
            modules = {"before": baseline, "after": current}
            layouts = {"whole": grib, "requested-messages": subset}
            if args.layout != "both":
                layouts = {args.layout: layouts[args.layout]}
            reference = None
            for layout, path in layouts.items():
                sources = {
                    name: local_source(module, path, directory / "reader-cache")
                    for name, module in modules.items()
                }
                rows = {
                    "asset_bytes": path.stat().st_size,
                    "asset_sha256": sha256(path),
                    "warmup_s": {},
                    "paired_samples": [],
                }
                result["layouts"][layout] = rows
                for variant in modules:
                    elapsed, output = measure(sources[variant], when, names)
                    rows["warmup_s"][variant] = elapsed
                    if reference is None:
                        reference = output
                        result["output"] = {
                            "shape": list(output.shape),
                            "dtype": str(output.dtype),
                            "dims": list(output.dims),
                        }
                    xr.testing.assert_identical(reference, output)
                    del output
                    print(f"{layout}: warmup {variant} {elapsed:.6f}s", flush=True)
                samples = {"before": [], "after": []}
                for repetition in range(args.repetitions):
                    order = (
                        ("before", "after")
                        if repetition % 2 == 0
                        else ("after", "before")
                    )
                    for variant in order:
                        elapsed, output = measure(sources[variant], when, names)
                        xr.testing.assert_identical(reference, output)
                        del output
                        samples[variant].append(elapsed)
                        rows["paired_samples"].append(
                            {
                                "pair": repetition + 1,
                                "variant": variant,
                                "seconds": elapsed,
                            }
                        )
                        save(args.output, result)
                        print(
                            f"{layout}: pair {repetition + 1} {variant} {elapsed:.6f}s",
                            flush=True,
                        )
                rows.update(
                    {
                        variant: distribution(values)
                        for variant, values in samples.items()
                    }
                )
                rows["index_diagnostics"] = {}
                for variant in modules:
                    counts, output = index_diagnostic(sources[variant], when, names)
                    xr.testing.assert_identical(reference, output)
                    del output
                    rows["index_diagnostics"][variant] = counts
                before, after = rows["before"]["median_s"], rows["after"]["median_s"]
                rows.update(
                    speedup=before / after,
                    reduction_percent=100 * (1 - after / before),
                    saved_s=before - after,
                )
                # Revisit fields and duplicate selections with each implementation.
                reordered = [names[10], names[0], names[-1], names[10], names[0]]
                xr.testing.assert_identical(
                    sources["before"](when, reordered),
                    sources["after"](when, reordered),
                )
                rows["correctness"] = {
                    "all_samples_identical": True,
                    "reordered_and_duplicate_fields_identical": True,
                    "checks": [
                        "values including NaNs",
                        "coordinates and order",
                        "dtype",
                        "dimensions",
                        "attributes",
                    ],
                }
                save(args.output, result)
                print(
                    f"{layout}: median {before:.6f}s -> {after:.6f}s; {rows['speedup']:.3f}x",
                    flush=True,
                )
    result["status"] = "complete"
    save(args.output, result)
    print(f"Results: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
