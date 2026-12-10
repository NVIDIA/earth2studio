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

"""Command-line entry point: ``python test/_lint/lint.py``."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from e2s_lint.core import LintError, registry
from e2s_lint.engine import Engine, changed_files
from e2s_lint.exceptions import RuleExceptions

REPO_ROOT = Path(__file__).resolve().parents[3]


def _cache_path(root: Path) -> Path | None:
    """Keep local caches caller-owned and bypass them in CI."""
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        return None
    identity = hashlib.blake2b(os.fsencode(root), digest_size=16).hexdigest()
    path = (
        Path.home() / ".cache/earth2studio-lint" / identity / "results.json"
    ).resolve()
    return None if path.is_relative_to(root) else path


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lint.py", description="Run Earth2Studio repository lint rules."
    )
    p.add_argument("paths", nargs="*", help="report findings only for these paths")
    p.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    p.add_argument("--select", default="", help="comma-separated rule ids or names")
    p.add_argument("--ignore", default="", help="comma-separated rule ids or names")
    p.add_argument("--list", action="store_true", help="list rules and exit")
    p.add_argument(
        "--changed",
        nargs="?",
        const="origin/main",
        metavar="BASE",
        help="report findings only for files changed since BASE (default origin/main)",
    )
    p.add_argument(
        "--format",
        choices=("text", "github", "json"),
        default="github" if os.environ.get("GITHUB_ACTIONS") == "true" else "text",
        help="output format (default: github on GitHub Actions, else text)",
    )
    p.add_argument(
        "--update-baseline",
        action="store_true",
        help="shrink existing baselines to current counts; never accept new findings",
    )
    p.add_argument("--no-cache", action="store_true", help="ignore the result cache")
    p.add_argument("--jobs", type=int, default=None, help="worker processes")
    return p


def _split(value: str) -> set[str]:
    return {v.strip() for v in value.split(",") if v.strip()}


def main(argv: Sequence[str] | None = None) -> int:
    """Run selected rules; return 0 clean, 1 violations, 2 usage or scan errors."""
    args = _parser().parse_args(argv)
    rules = registry()

    if args.list:
        for rule in rules.values():
            print(f"{rule.id}  {rule.name:<24} {rule.summary}")
        return 0

    by_key = {k: r for r in rules.values() for k in (r.id, r.name)}
    select, ignore = _split(args.select), _split(args.ignore)
    unknown = sorted((select | ignore) - by_key.keys())
    if unknown:
        print(f"error: unknown rule(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    chosen = {by_key[k] for k in select} if select else set(rules.values())
    chosen -= {by_key[k] for k in ignore}

    root = args.root.resolve()
    if not root.is_dir():
        print(f"error: scan root is not a directory: {root}", file=sys.stderr)
        return 2
    selected: list[str] | None = None
    try:
        if args.paths:
            selected = [
                Path(os.path.relpath(Path(p).resolve(), root)).as_posix()
                for p in args.paths
            ]
            if "." in selected:
                selected = None
        if args.changed:
            changed = changed_files(root, args.changed)
            selected = (
                changed
                if selected is None
                else [
                    c
                    for c in changed
                    if any(
                        c == s or c.startswith(s.rstrip("/") + "/") for s in selected
                    )
                ]
            )
    except LintError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.update_baseline and selected is not None:
        print("error: --update-baseline needs a full run", file=sys.stderr)
        return 2

    cache = None if args.no_cache else _cache_path(root)
    engine = Engine(root, cache_path=cache, jobs=args.jobs)
    report = engine.run(chosen, selected)

    if args.update_baseline and not report.errors:
        for cls in sorted(chosen, key=lambda r: r.id):
            current = RuleExceptions.load(engine.exceptions_dir, cls.id)
            updated = current.updated(report.raw.get(cls.id, []))
            path = engine.exceptions_dir / f"{cls.id}.toml"
            if updated.exceptions or updated.baseline:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(updated.dump(), encoding="utf-8")
            elif path.exists():
                path.unlink()
        report = engine.run(chosen, selected)

    for error in report.errors:
        print(f"error: {error}", file=sys.stderr)
    if args.format == "json":
        print(json.dumps([v.__dict__ for v in report.violations], indent=2))
    else:
        for v in report.violations:
            print(v.format_github() if args.format == "github" else v.format())
    print(
        f"{len(chosen)} rule(s), {report.files} file(s) ({report.checked} checked), "
        f"{len(report.violations)} violation(s), {len(report.errors)} error(s) "
        f"in {report.seconds:.2f}s",
        file=sys.stderr,
    )
    if report.errors:
        return 2
    return 1 if report.violations else 0
