# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Portable FCN3 tools; discovery and planning require only the Python standard library."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
VARIABLES = ("u10m", "v10m", "u100m", "v100m", "t2m", "msl", "tcwv") + tuple(
    f"{field}{level}" for field in ("u", "v", "z", "t", "q") for level in LEVELS
)


@dataclass(frozen=True)
class Request:
    """Validated forecast request, independent of any assistant or scientific runtime."""

    time: str
    hours: int = 24
    members: int = 1
    seed: int = 0
    batch_size: int = 1
    variables: tuple[str, ...] = ("t2m", "u10m", "v10m")
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        """Normalize UTC and reject unsupported requests before expensive work."""
        initial = datetime.fromisoformat(self.time.replace("Z", "+00:00"))
        initial = (
            initial.replace(tzinfo=timezone.utc) if initial.tzinfo is None else initial
        )
        initial = initial.astimezone(timezone.utc)
        if initial < datetime(1940, 1, 1, tzinfo=timezone.utc):
            raise ValueError(
                "ARCO ERA5 initialization must be on or after 1940-01-01 UTC"
            )
        if initial.minute or initial.second or initial.microsecond:
            raise ValueError("ARCO ERA5 initialization must be on an exact UTC hour")
        object.__setattr__(self, "time", initial.strftime("%Y-%m-%dT%H:%M:%S"))
        for name in ("hours", "members", "seed", "batch_size"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.hours < 6 or self.hours % 6:
            raise ValueError("hours must be a positive multiple of 6")
        if self.members < 1 or not 1 <= self.batch_size <= self.members:
            raise ValueError(
                "members must be positive; batch_size must be in [1, members]"
            )
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if not self.variables or len(set(self.variables)) != len(self.variables):
            raise ValueError("variables must be nonempty and unique")
        unknown = set(self.variables) - set(VARIABLES)
        if unknown:
            raise ValueError(f"Unsupported FCN3 variables: {sorted(unknown)}")
        if not self.device.startswith("cuda:") or not self.device[5:].isdigit():
            raise ValueError(
                "This recipe requires an explicit CUDA device, e.g. cuda:0"
            )

    def plan(self) -> dict[str, Any]:
        """Describe execution and estimate float32 storage without loading dependencies."""
        leads = list(range(0, self.hours + 1, 6))
        return {
            "model": "FCN3",
            "source": "ARCO_ERA5",
            "request": asdict(self),
            "lead_hours": leads,
            "estimated_uncompressed_bytes": (
                self.members * len(leads) * len(self.variables) * 721 * 1440 * 4
            ),
        }


def about() -> dict[str, Any]:
    """Return the recipe's capabilities without importing the inference stack."""
    return {
        "model": "FourCastNet 3 (FCN3)",
        "commands": ["about", "plan", "run", "inspect"],
        "source": "ARCO_ERA5",
        "step_hours": 6,
        "grid": {"lat": [90, -90, 721], "lon": [0, 359.75, 1440]},
        "variables": VARIABLES,
        "stochastic": True,
        "gpu_planning_budget_gb": 80,
        "execution": "synchronous; one process per forecast; no resume",
    }


def write_manifest(output: Path, manifest: dict[str, Any]) -> None:
    """Atomically replace the run receipt after a state transition."""
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output / "manifest.json")


def execute(request: Request, store: Path) -> dict[str, Any]:
    """Run the real Earth2Studio workflows and close output before returning provenance."""
    import numpy as np
    import torch

    import earth2studio
    from earth2studio.data import ARCO_ERA5
    from earth2studio.io import ZarrBackend
    from earth2studio.models.px import FCN3
    from earth2studio.perturbation import Zero
    from earth2studio.run import deterministic, ensemble

    device = torch.device(request.device)
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device unavailable: {request.device}")
    package = FCN3.load_default_package()
    model = FCN3.load_model(package)
    model.set_rng(request.seed)
    io = ZarrBackend(str(store))
    try:
        common: dict[str, Any] = {
            "time": [request.time],
            "nsteps": request.hours // 6,
            "prognostic": model,
            "data": ARCO_ERA5(),
            "io": io,
            "output_coords": {"variable": np.array(request.variables)},
            "device": device,
        }
        if request.members == 1:
            deterministic(**common)
        else:
            ensemble(
                **common,
                nensemble=request.members,
                batch_size=request.batch_size,
                perturbation=Zero(),
            )
    finally:
        io.close()
    return {
        "earth2studio_version": earth2studio.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
    }


def run(request: Request, output: Path) -> dict[str, Any]:
    """Reserve a fresh directory and preserve honest state on failure or interruption."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        **request.plan(),
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "output": str(output),
        "store": "forecast.zarr",
    }
    write_manifest(output, manifest)
    try:
        manifest["runtime"] = execute(request, output / "forecast.zarr")
    except BaseException as error:
        manifest["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_manifest(output, manifest)
    return manifest


def inspect(output: Path) -> dict[str, Any]:
    """Read the manifest and, only for a complete run, open output metadata on CPU."""
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["status"] == "complete":
        import xarray as xr

        with xr.open_zarr(
            output / "forecast.zarr", consolidated=False, chunks=None
        ) as ds:
            manifest["dataset"] = {
                "sizes": dict(ds.sizes),
                "variables": list(ds.data_vars),
            }
    return manifest


def main() -> None:
    """Expose tools as subcommands with JSON stdout and diagnostics on stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("about", help="Show model and recipe capabilities")
    for name in ("plan", "run"):
        command = commands.add_parser(name)
        command.add_argument(
            "--time", required=True, help="ISO initialization; UTC if naive"
        )
        command.add_argument("--hours", type=int, default=24)
        command.add_argument("--members", type=int, default=1)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--batch-size", type=int, default=1)
        command.add_argument("--variables", nargs="+", default=["t2m", "u10m", "v10m"])
        command.add_argument("--device", default="cuda:0")
        command.add_argument(
            "--output", type=Path, required=True, help="New run directory"
        )
    commands.add_parser("inspect").add_argument("output", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("command")
    try:
        with redirect_stdout(sys.stderr):
            if action == "about":
                result = about()
            elif action == "inspect":
                result = inspect(args["output"])
            else:
                output = args.pop("output")
                args["variables"] = tuple(args["variables"])
                request = Request(**args)
                if output.exists():
                    raise FileExistsError(f"Use a new output directory: {output}")
                result = (
                    {**request.plan(), "output": str(output.resolve())}
                    if action == "plan"
                    else run(request, output)
                )
    except Exception as error:
        print(
            json.dumps({"error": f"{type(error).__name__}: {error}"}), file=sys.stderr
        )
        raise SystemExit(1) from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
