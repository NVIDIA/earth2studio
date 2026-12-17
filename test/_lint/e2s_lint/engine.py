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

"""Lint engine: file discovery, parallel cached file checks and reporting."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

from e2s_lint.core import (
    Import,
    LintError,
    Project,
    Rule,
    SourceFile,
    Violation,
    matches,
    module_name,
)
from e2s_lint.exceptions import RuleExceptions

PACKAGE_DIR = Path(__file__).resolve().parent
PARALLEL_MIN_FILES = 48


def git_files(root: Path) -> list[str]:
    """Return tracked and untracked, non-ignored files under ``root``."""
    try:
        cmd = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        out = subprocess.run(  # noqa: S603
            cmd,  # noqa: S607
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout.decode()
        files = [f for f in out.split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", ".venv", ".tox", ".cache", "build", "node_modules"}
        files = [
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and not skip.intersection(p.relative_to(root).parts)
        ]
    return sorted(f for f in files if (root / f).is_file())


def changed_files(root: Path, base: str) -> list[str]:
    """Return files changed relative to the merge base with ``base`` plus local edits."""

    def git(*args: str) -> list[str]:
        out = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout.decode()
        return [f for f in out.split("\0") if f]

    try:
        merge_base = git("merge-base", base, "HEAD")[0].strip()
        files = set(git("diff", "--name-only", "-z", merge_base))
        files.update(git("ls-files", "--others", "--exclude-standard", "-z"))
    except (OSError, IndexError, subprocess.CalledProcessError) as e:
        raise LintError(f"cannot list changes against {base}: {e}") from e
    return sorted(files)


def engine_version() -> str:
    """Digest of the lint package sources; any rule change invalidates the cache."""
    digest = hashlib.blake2b(digest_size=16)
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        digest.update(path.relative_to(PACKAGE_DIR).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass
class FileResult:
    """Cached per-file output: violations per rule and resolved imports."""

    digest: str
    violations: dict[str, list[Violation]]
    imports: list[Import] | None

    @classmethod
    def decode(cls, data: dict) -> FileResult:
        """Validate data-only cache records before constructing typed results."""
        digest = data["digest"]
        if not isinstance(digest, str) or not isinstance(data["violations"], dict):
            raise ValueError("invalid cached result")
        violations = {}
        for rule, items in data["violations"].items():
            if not isinstance(items, list):
                raise ValueError("invalid cached violations")
            found = [Violation(**item) for item in items]
            for v in found:
                if (
                    type(v.line) is not int
                    or v.line < 0
                    or not all(
                        isinstance(s, str)
                        for s in (v.path, v.rule, v.message, v.key, v.hint)
                    )
                    or v.rule != rule
                ):
                    raise ValueError("invalid cached violation")
            violations[rule] = found
        imports = data["imports"]
        if imports is not None:
            if not isinstance(imports, list):
                raise ValueError("invalid cached imports")
            imports = [Import(*item) for item in imports]
            for i in imports:
                if (
                    type(i.line) is not int
                    or i.line < 1
                    or not isinstance(i.base, str)
                    or not all(
                        s is None or isinstance(s, str) for s in (i.name, i.exposed)
                    )
                    or type(i.module_scope) is not bool
                ):
                    raise ValueError("invalid cached import")
        return cls(digest, violations, imports)


def _check_file(
    path: str, data: bytes, digest: str, rules: Sequence[type[Rule]], index: bool
) -> tuple[str, FileResult | None, str | None]:
    """Run file rules on one file; executed in worker processes."""
    try:
        source = SourceFile(path, data.decode("utf-8"))
        results = {cls.id: list(cls().check_file(source)) for cls in rules}
        imports = source.imports if index else None
    except (LintError, UnicodeDecodeError, ValueError) as e:
        return path, None, str(e)
    return path, FileResult(digest, results, imports), None


def _check_batch(
    jobs: list[tuple[str, bytes, str, tuple[type[Rule], ...], bool]],
) -> list[tuple[str, FileResult | None, str | None]]:
    return [_check_file(*job) for job in jobs]


@dataclass
class Report:
    """Result of a lint run."""

    violations: list[Violation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    files: int = 0
    checked: int = 0
    seconds: float = 0.0
    raw: dict[str, list[Violation]] = field(default_factory=dict)


class Engine:
    """Run rules against a repository.

    Args:
        root: Repository root.
        exceptions_dir: Directory holding ``<ID>.toml`` exception files.
        cache_path: JSON cache for per-file results, or ``None`` to disable.
        jobs: Worker processes for file checks; ``None`` uses the CPU count.
    """

    def __init__(
        self,
        root: Path,
        exceptions_dir: Path | None = None,
        cache_path: Path | None = None,
        jobs: int | None = None,
    ) -> None:
        self.root = root
        self.exceptions_dir = exceptions_dir or root / "test/_lint/exceptions"
        self.cache_path = cache_path
        self.jobs = jobs if jobs is not None else min(os.cpu_count() or 1, 16)

    def _load_cache(self, version: str) -> dict[str, FileResult]:
        if self.cache_path is None:
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data["version"] != version:
                return {}
            entries = data["entries"]
            if not isinstance(entries, dict):
                return {}
        except (OSError, ValueError, TypeError, KeyError):
            return {}
        decoded = {}
        for path, entry in entries.items():
            try:
                decoded[path] = FileResult.decode(entry)
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        return decoded

    def _save_cache(self, version: str, entries: dict[str, FileResult]) -> None:
        if self.cache_path is None:
            return
        tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": version,
                        "entries": {p: asdict(r) for p, r in entries.items()},
                    },
                    f,
                )
            tmp.replace(self.cache_path)
        except OSError as e:
            print(
                f"warning: cannot write lint cache {self.cache_path}: {e}",
                file=sys.stderr,
            )
        finally:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)

    def _run_files(
        self,
        rules: Sequence[type[Rule]],
        index_globs: tuple[str, ...],
        paths: list[str],
        all_paths: list[str],
        report: Report,
    ) -> dict[str, FileResult]:
        version = engine_version() + ",".join(sorted(r.id for r in rules))
        cache = self._load_cache(version)
        results: dict[str, FileResult] = {}
        pending = []
        for path in paths:
            applicable = tuple(
                r
                for r in rules
                if r.has_file_check() and matches(path, r.include, r.exclude)
            )
            index = path.endswith(".py") and matches(path, index_globs)
            if not applicable and not index:
                continue
            data = (self.root / path).read_bytes()
            digest = hashlib.blake2b(data, digest_size=16).hexdigest()
            hit = cache.get(path)
            if hit is not None and hit.digest == digest:
                results[path] = hit
            else:
                pending.append((path, data, digest, applicable, index))
        report.checked = len(pending)
        if len(pending) >= PARALLEL_MIN_FILES and self.jobs > 1:
            methods = multiprocessing.get_all_start_methods()
            context = multiprocessing.get_context("fork" if "fork" in methods else None)
            size = max(8, len(pending) // (self.jobs * 4))
            batches = [pending[i : i + size] for i in range(0, len(pending), size)]
            with ProcessPoolExecutor(self.jobs, mp_context=context) as pool:
                outputs = [
                    o for batch in pool.map(_check_batch, batches) for o in batch
                ]
        else:
            outputs = _check_batch(pending)
        for path, result, error in outputs:
            if result is None:
                report.errors.append(f"{path}: {error}")
            else:
                results[path] = result
        if not report.errors:
            cache.update(results)
            self._save_cache(version, {p: cache[p] for p in all_paths if p in cache})
        return results

    def run(
        self,
        rules: Iterable[type[Rule]],
        selected: Iterable[str] | None = None,
    ) -> Report:
        """Run ``rules`` and return a report.

        Args:
            rules: Rule classes to run.
            selected: Restrict findings to these repository paths or directories.
                Cross-file rules still see the whole repository.
        """
        start = time.perf_counter()
        rules = sorted(set(rules), key=lambda r: r.id)
        report = Report()
        if not self.root.is_dir():
            report.errors.append(f"scan root is not a directory: {self.root}")
            return report
        paths = git_files(self.root)
        chosen: set[str] | None = None
        if selected is not None:
            prefixes = tuple(p.rstrip("/") for p in selected)
            if "." not in prefixes:
                chosen = {
                    p
                    for p in paths
                    if any(p == s or p.startswith(s + "/") for s in prefixes)
                }
        report.files = len(paths) if chosen is None else len(chosen)

        index_globs = tuple(g for r in rules for g in getattr(r, "index", ()))
        file_paths = [
            p for p in paths if chosen is None or p in chosen or matches(p, index_globs)
        ]
        results = self._run_files(rules, index_globs, file_paths, paths, report)

        imports = {
            module: r.imports
            for p, r in results.items()
            if r.imports is not None and (module := module_name(p)) is not None
        }
        project = Project(self.root, paths, imports)

        raw: dict[str, list[Violation]] = defaultdict(list)
        for path, result in results.items():
            if chosen is not None and path not in chosen:
                continue
            for rule_id, found in result.violations.items():
                raw[rule_id].extend(found)
        for cls in rules:
            try:
                found = list(cls().check(project))
            except (LintError, OSError, UnicodeDecodeError) as e:
                report.errors.append(f"{cls.id}: {e}")
                continue
            raw[cls.id].extend(v for v in found if chosen is None or v.path in chosen)

        for cls in rules:
            try:
                waivers = RuleExceptions.load(self.exceptions_dir, cls.id)
            except LintError as e:
                report.errors.append(str(e))
                continue
            report.violations.extend(waivers.apply(raw[cls.id], chosen))
        report.raw = dict(raw)
        report.violations = sorted(set(report.violations))
        report.seconds = time.perf_counter() - start
        return report
