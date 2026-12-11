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

"""Code style rules backed by baselines for existing debt."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from e2s_lint.core import Rule, SourceFile, Violation, register

APACHE_LICENSE = """# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.""".splitlines()
DIRECTIVE_RE = re.compile(
    r"#\s*(?:type:|noqa|pragma|fmt:|pylint:|mypy:|ruff:|flake8:|isort:|pyright:)",
    re.IGNORECASE,
)


def _license_end(file: SourceFile) -> int:
    lines = file.lines
    end = 0
    while end < len(lines) and lines[end].startswith(
        ("# SPDX-FileCopyrightText:", "# SPDX-License-Identifier:")
    ):
        end += 1
    start = end
    while start < len(lines) and lines[start].strip() in ("", "#"):
        start += 1
    if [
        s.removeprefix("#").strip() for s in lines[start : start + len(APACHE_LICENSE)]
    ] == [s.removeprefix("#").strip() for s in APACHE_LICENSE]:
        return start + len(APACHE_LICENSE)
    return end


@register
class NoTestComments(Rule):
    """Tests should explain themselves through names, asserts and docstrings."""

    id = "E2S201"
    name = "no-test-comments"
    summary = "No explanatory comments in test files; use names or docstrings."
    include = ("test/**/test_*.py", "test/**/conftest.py")

    def check_file(self, file: SourceFile) -> Iterator[Violation]:
        """Yield comments other than the license header and tool directives."""
        header_end = _license_end(file)
        for comment in file.comments:
            if comment.line <= header_end or DIRECTIVE_RE.match(comment.text):
                continue
            yield self.violation(
                file.path,
                comment.line,
                "comment in test file",
                hint="rename, assert or move the reason into a docstring",
            )


def _public_functions(tree: ast.Module) -> Iterator[tuple[str, ast.AST]]:
    def visit(body: list[ast.AST], prefix: str) -> Iterator[tuple[str, ast.AST]]:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
                if not name.startswith("_") or (
                    name.startswith("__") and name.endswith("__")
                ):
                    yield f"{prefix}{name}", node
            elif isinstance(node, ast.ClassDef):
                if not node.name.startswith("_"):
                    yield from visit(node.body, f"{prefix}{node.name}.")
            else:
                yield from visit(list(ast.iter_child_nodes(node)), prefix)

    yield from visit(tree.body, "")


@register
class NoPublicVarargs(Rule):
    """Public package APIs should declare explicit parameters."""

    id = "E2S202"
    name = "no-public-varargs"
    summary = "Public functions in earth2studio/ do not take *args or **kwargs."
    include = ("earth2studio/**/*.py",)

    def check_file(self, file: SourceFile) -> Iterator[Violation]:
        """Yield public functions with variadic parameters."""
        if any(part.startswith("_") for part in file.path.split("/")[:-1]):
            return
        for qualname, node in _public_functions(file.tree):
            args = node.args
            names = [f"*{a.arg}" for a in (args.vararg,) if a] + [
                f"**{a.arg}" for a in (args.kwarg,) if a
            ]
            if names:
                yield self.violation(
                    file.path,
                    node.lineno,
                    f"{qualname} takes {', '.join(names)}",
                    key=f"{file.path}::{qualname}",
                    hint="declare explicit parameters",
                )
