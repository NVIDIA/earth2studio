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

"""Core types for Earth2Studio repository lint rules.

Rules are small classes registered with :func:`register`. Per-file checks run in
parallel worker processes and are cached by content hash; cross-file checks run
once against a :class:`Project` that exposes shared repository indexes.
"""

from __future__ import annotations

import ast
import fnmatch
import io
import re
import tokenize
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path, PurePosixPath
from typing import ClassVar, NamedTuple

RULE_ID_RE = re.compile(r"^E2S\d{3}$")
RULE_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@dataclass(frozen=True, order=True)
class Violation:
    """A single lint finding.

    Attributes:
        path: Repository-relative POSIX path.
        line: 1-based line number, or 0 for file or repository-level findings.
        rule: Rule identifier, for example ``E2S101``.
        message: Human-readable description.
        key: Stable, line-independent identifier used by exception files.
            Defaults to ``path``.
        hint: Optional suggestion for fixing the finding.
    """

    path: str
    line: int
    rule: str
    message: str
    key: str = ""
    hint: str = ""

    def __post_init__(self) -> None:
        if not self.key:
            object.__setattr__(self, "key", self.path)

    def format(self) -> str:
        """Return ``path:line: RULE message`` text."""
        hint = f" ({self.hint})" if self.hint else ""
        return f"{self.path}:{self.line}: {self.rule} {self.message}{hint}"

    def format_github(self) -> str:
        """Return a GitHub Actions error annotation."""
        line = f",line={self.line}" if self.line else ""
        hint = f" ({self.hint})" if self.hint else ""
        return f"::error file={self.path}{line},title={self.rule}::{self.message}{hint}"


class LintError(Exception):
    """Raised when a rule cannot complete its scan (exit code 2)."""


class Import(NamedTuple):
    """An import statement resolved to absolute module names.

    Attributes:
        line: Line number of the statement.
        base: Imported module, or the ``from`` module.
        name: Name imported by ``from base import name``; ``None`` for ``import base``.
        exposed: Name bound in the importing module.
        module_scope: Whether the statement runs at import time (not in a function
            or class body).
    """

    line: int
    base: str
    name: str | None
    exposed: str
    module_scope: bool


class Comment(NamedTuple):
    """A comment token: 1-based line, 0-based column and text including ``#``."""

    line: int
    col: int
    text: str


def module_name(path: str) -> str | None:
    """Return the dotted module for a repository ``.py`` path, if importable."""
    pure = PurePosixPath(path)
    if pure.suffix != ".py":
        return None
    parts = pure.with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(p.isidentifier() for p in parts):
        return None
    return ".".join(parts)


@dataclass
class SourceFile:
    """A repository file with lazily computed text, AST, comments and imports."""

    path: str
    text: str

    @cached_property
    def lines(self) -> list[str]:
        """File contents split into lines."""
        return self.text.splitlines()

    @cached_property
    def tree(self) -> ast.Module:
        """Parsed Python AST; raises :class:`LintError` on syntax errors."""
        try:
            return ast.parse(self.text, filename=self.path)
        except SyntaxError as e:
            raise LintError(f"{self.path}:{e.lineno}: cannot parse: {e.msg}") from e

    @cached_property
    def comments(self) -> list[Comment]:
        """Comment tokens in source order."""
        try:
            tokens = tokenize.generate_tokens(io.StringIO(self.text).readline)
            return [
                Comment(t.start[0], t.start[1], t.string)
                for t in tokens
                if t.type == tokenize.COMMENT
            ]
        except (tokenize.TokenError, SyntaxError) as e:
            raise LintError(f"{self.path}: cannot tokenize: {e}") from e

    @cached_property
    def module(self) -> str | None:
        """Dotted module name, or ``None`` for files outside a Python package path."""
        return module_name(self.path)

    @cached_property
    def imports(self) -> list[Import]:
        """All import statements, including function-local and type-only ones."""
        module = self.module or ""
        is_package = PurePosixPath(self.path).stem == "__init__"
        package = module if is_package else module.rpartition(".")[0]
        found: list[Import] = []
        pending: list[tuple[ast.AST, bool]] = [(self.tree, True)]
        scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        while pending:
            node, top = pending.pop()
            inner = top and not isinstance(node, scopes)
            pending.extend((child, inner) for child in ast.iter_child_nodes(node))
            if isinstance(node, ast.Import):
                for alias in node.names:
                    exposed = alias.asname or alias.name.partition(".")[0]
                    found.append(Import(node.lineno, alias.name, None, exposed, top))
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".") if package else []
                    if node.level > len(parts):
                        raise LintError(
                            f"{self.path}:{node.lineno}: relative import escapes package"
                        )
                    keep = parts[: len(parts) - node.level + 1]
                    base = ".".join(keep + ([base] if base else []))
                for alias in node.names:
                    exposed = alias.asname or alias.name
                    found.append(Import(node.lineno, base, alias.name, exposed, top))
        return sorted(found)


def _segment_regex(segment: str) -> str:
    out = []
    i = 0
    while i < len(segment):
        c = segment[i]
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[" and (end := segment.find("]", i + 2)) != -1:
            body = segment[i + 1 : end]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append(f"[{body}]")
            i = end
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


@lru_cache(maxsize=1024)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    segments = pattern.split("/")
    out = ""
    for i, segment in enumerate(segments):
        last = i == len(segments) - 1
        if segment == "**":
            out += ".*" if last else "(?:[^/]+/)*"
        else:
            out += _segment_regex(segment) + ("" if last else "/")
    return re.compile(out + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX path against a glob.

    Patterns without ``/`` match the file name in any directory. Otherwise the
    pattern matches the full path; ``*`` stays within one directory and a
    ``**`` segment spans zero or more directories.
    """
    if "/" not in pattern:
        return fnmatch.fnmatchcase(PurePosixPath(path).name, pattern)
    return _glob_regex(pattern).match(path) is not None


def matches(path: str, include: Iterable[str], exclude: Iterable[str] = ()) -> bool:
    """Return whether ``path`` matches any ``include`` and no ``exclude`` glob."""
    return any(glob_match(path, g) for g in include) and not any(
        glob_match(path, g) for g in exclude
    )


class Rule:
    """Base class for lint rules.

    Subclasses set ``id``, ``name`` and ``summary`` and override one or both hooks:

    - :meth:`check_file` runs for each file matching ``include``/``exclude``. It
      runs in worker processes and is cached by file content, so it must depend
      only on that file.
    - :meth:`check` runs once with the :class:`Project` for cross-file checks.

    Rules must not print, call git or read exception files; the engine handles
    discovery, caching, exceptions, baselines and output.
    """

    id: ClassVar[str]
    name: ClassVar[str]
    summary: ClassVar[str]
    include: ClassVar[tuple[str, ...]] = ("*.py",)
    exclude: ClassVar[tuple[str, ...]] = ()
    index: ClassVar[tuple[str, ...]] = ()
    """Globs of Python files whose imports :meth:`check` reads via the project.

    Indexed imports are computed in parallel and cached with file results.
    """

    def check_file(self, file: SourceFile) -> Iterable[Violation]:
        """Yield violations for one file."""
        return ()

    def check(self, project: Project) -> Iterable[Violation]:
        """Yield cross-file violations for the repository."""
        return ()

    @classmethod
    def has_file_check(cls) -> bool:
        """Return whether the rule overrides :meth:`check_file`."""
        return cls.check_file is not Rule.check_file

    def violation(
        self, path: str, line: int, message: str, key: str = "", hint: str = ""
    ) -> Violation:
        """Create a violation attributed to this rule."""
        return Violation(path, line, self.id, message, key, hint)


class Project:
    """Repository view shared by cross-file rules.

    Attributes:
        root: Repository root.
        paths: Repository-relative files visible to the run (git tracked and
            untracked, non-ignored).
    """

    def __init__(
        self,
        root: Path,
        paths: Iterable[str],
        imports: dict[str, list[Import]] | None = None,
    ) -> None:
        self.root = root
        self.paths = tuple(paths)
        self._imports = imports or {}
        self._sources: dict[str, SourceFile] = {}

    def files(
        self, include: Iterable[str] = ("*",), exclude: Iterable[str] = ()
    ) -> list[str]:
        """Return repository paths matching ``include`` and not ``exclude``."""
        include, exclude = tuple(include), tuple(exclude)
        return [p for p in self.paths if matches(p, include, exclude)]

    def source(self, path: str) -> SourceFile:
        """Return a cached :class:`SourceFile` read from disk."""
        if path not in self._sources:
            text = (self.root / path).read_text(encoding="utf-8")
            self._sources[path] = SourceFile(path, text)
        return self._sources[path]

    @cached_property
    def modules(self) -> dict[str, str]:
        """Map dotted module names to their repository paths."""
        found = {}
        for path in self.files(["*.py"]):
            module = module_name(path)
            if module is not None:
                found[module] = path
        return found

    @cached_property
    def packages(self) -> set[str]:
        """Modules plus every parent package, including namespace directories."""
        found = set(self.modules)
        for module in self.modules:
            parts = module.split(".")
            found.update(".".join(parts[:i]) for i in range(1, len(parts)))
        return found

    def imports(self, module: str) -> list[Import]:
        """Return resolved imports of ``module`` (cached across runs)."""
        if module in self._imports:
            return self._imports[module]
        path = self.modules.get(module)
        found = self.source(path).imports if path else []
        self._imports[module] = found
        return found


_REGISTRY: dict[str, type[Rule]] = {}


def register(cls: type[Rule]) -> type[Rule]:
    """Class decorator that adds a rule to the registry."""
    for attr in ("id", "name", "summary"):
        if not isinstance(getattr(cls, attr, None), str):
            raise TypeError(f"{cls.__name__} must define a string `{attr}`")
    if not RULE_ID_RE.match(cls.id):
        raise ValueError(f"{cls.__name__}: rule id {cls.id!r} must match E2S###")
    if not RULE_NAME_RE.match(cls.name):
        raise ValueError(f"{cls.__name__}: rule name {cls.name!r} must be kebab-case")
    for other in _REGISTRY.values():
        if other is not cls and other.__qualname__ != cls.__qualname__:
            if other.id == cls.id or other.name == cls.name:
                raise ValueError(f"{cls.__name__} duplicates rule {other.id}")
    _REGISTRY[cls.id] = cls
    return cls


def registry() -> dict[str, type[Rule]]:
    """Return registered rules keyed by id, loading built-in rule modules."""
    from e2s_lint import rules  # noqa: F401  (import registers rules)

    return dict(sorted(_REGISTRY.items()))
