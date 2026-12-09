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

import subprocess
import sys
from pathlib import Path

import pytest

LINT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LINT_DIR))

from e2s_lint import (  # noqa: E402
    Engine,
    Rule,
    SourceFile,
    glob_match,
    register,
    registry,
)
from e2s_lint.cli import main  # noqa: E402
from e2s_lint.exceptions import RuleExceptions  # noqa: E402
from e2s_lint.rules.import_boundaries import ImportBoundary  # noqa: E402
from e2s_lint.rules.style import NoPublicVarargs, NoTestComments  # noqa: E402
from e2s_lint.rules.suppressions import SuppressionCodes  # noqa: E402


class FlagTodo(Rule):
    id = "E2S900"
    name = "flag-todo"
    summary = "Test rule."
    include = ("src/*.py",)

    def check_file(self, file):
        for number, line in enumerate(file.lines, 1):
            if "TODO" in line:
                yield self.violation(file.path, number, "todo")


class Boundary(ImportBoundary):
    id = "E2S901"
    name = "test-boundary"
    summary = "Test boundary."
    index = ("pkg/**/*.py",)
    roots = {"pkg.models": ("base",)}


def write(root, files):
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)


def repo(tmp_path, files):
    write(tmp_path, files)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)  # noqa: S607
    return tmp_path


def lint(root, rules, selected=None, cache=None):
    return Engine(root, root / "exceptions", cache, jobs=1).run(rules, selected)


@pytest.mark.parametrize(
    "path,pattern,expected",
    [
        ("a/b/c.py", "*.py", True),
        ("a/b/c.py", "a/*.py", False),
        ("a/b/c.py", "a/**/*.py", True),
        ("a/c.py", "a/**/*.py", True),
        ("a/b/c.py", "a/**", True),
        ("test/x/test_a.py", "test/**/test_*.py", True),
        ("test/x/a.py", "test/**/test_*.py", False),
    ],
)
def test_glob_match(path, pattern, expected):
    assert glob_match(path, pattern) is expected


def test_source_file_indexes():
    source = SourceFile(
        "pkg/models/a.py",
        "import os.path\nfrom . import b  # noqa: F401\n"
        "def f():\n    from ..x import y as z\n",
    )
    assert source.module == "pkg.models.a"
    assert [c.text for c in source.comments] == ["# noqa: F401"]
    assert [(i.base, i.name, i.exposed, i.module_scope) for i in source.imports] == [
        ("os.path", None, "os", True),
        ("pkg.models", "b", "b", True),
        ("pkg.x", "y", "z", False),
    ]


def test_engine_respects_gitignore_and_paths(tmp_path):
    root = repo(
        tmp_path,
        {
            ".gitignore": "src/ignored.py\n",
            "src/a.py": "# TODO\n",
            "src/b.py": "# TODO\n",
            "src/ignored.py": "# TODO\n",
            "other/c.py": "# TODO\n",
        },
    )
    assert [v.path for v in lint(root, [FlagTodo]).violations] == [
        "src/a.py",
        "src/b.py",
    ]
    assert [v.path for v in lint(root, [FlagTodo], ["src/b.py"]).violations] == [
        "src/b.py"
    ]


def test_engine_reports_parse_errors(tmp_path):
    root = repo(tmp_path, {"src/a.py": "def (:\n"})

    class ParseAll(FlagTodo):
        def check_file(self, file):
            file.tree
            return ()

    report = lint(root, [ParseAll])
    assert report.violations == [] and "cannot parse" in report.errors[0]


def test_engine_cache_and_parallel(tmp_path):
    files = {f"src/m{i}.py": "# TODO\n" if i % 2 else "x = 1\n" for i in range(64)}
    root = repo(tmp_path, files)
    cache = tmp_path / ".cache/results.pickle"
    serial = lint(root, [FlagTodo], cache=cache)
    assert serial.checked == 64 and len(serial.violations) == 32
    warm = lint(root, [FlagTodo], cache=cache)
    assert warm.checked == 0 and warm.violations == serial.violations
    (root / "src/m0.py").write_text("# TODO\n")
    assert lint(root, [FlagTodo], cache=cache).checked == 1
    parallel = Engine(root, root / "exceptions", None, jobs=4).run([FlagTodo])
    assert len(parallel.violations) == 33


def test_exceptions_and_baseline(tmp_path):
    root = repo(
        tmp_path,
        {
            "src/a.py": "# TODO\n# TODO\n",
            "src/b.py": "# TODO\n",
            "exceptions/E2S900.toml": '[[exception]]\nkey = "src/b.py"\nreason = "ok"\n\n'
            '[baseline]\n"src/a.py" = 2\n',
        },
    )
    assert lint(root, [FlagTodo]).violations == []
    (root / "src/b.py").write_text("x = 1\n")
    (root / "src/a.py").write_text("# TODO\n")
    stale = lint(root, [FlagTodo]).violations
    assert {v.key for v in stale} == {"stale:src/b.py", "stale:src/a.py"}
    (root / "src/a.py").write_text("# TODO\n" * 3)
    assert len(lint(root, [FlagTodo], ["src/a.py"]).violations) == 3


def test_exception_file_validation(tmp_path):
    (tmp_path / "E2S900.toml").write_text('[[exception]]\nkey = "a"\nreason = ""\n')
    with pytest.raises(Exception, match="reason"):
        RuleExceptions.load(tmp_path, "E2S900")
    waivers = RuleExceptions("E2S900", {"k": "why"}, {"a.py": 3})
    (tmp_path / "E2S900.toml").write_text(waivers.dump())
    assert RuleExceptions.load(tmp_path, "E2S900") == waivers


def test_register_validation():
    class BadId(FlagTodo):
        id = "X1"

    class BadName(FlagTodo):
        name = "Bad Name"

    with pytest.raises(ValueError):
        register(BadId)
    with pytest.raises(ValueError):
        register(BadName)


def test_registry_rules_are_well_formed():
    rules = registry()
    assert rules and len({r.name for r in rules.values()}) == len(rules)
    assert all(r.summary for r in rules.values())


def test_import_boundary(tmp_path):
    root = repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/models/__init__.py": "from pkg.models.a import A\n",
            "pkg/models/base.py": "",
            "pkg/models/a.py": "from pkg.models.base import B\nA = 1\n",
            "pkg/models/b.py": "from pkg.models import A\n",
            "pkg/models/c.py": "from . import base\nfrom .nested import x\n",
            "pkg/models/d.py": "def f():\n    import pkg.models.c\n",
            "pkg/models/e.py": "import pkg.models\n",
            "pkg/models/nested/x.py": "",
        },
    )
    found = {v.key for v in lint(root, [Boundary]).violations}
    assert found == {
        "pkg.models.b -> pkg.models.a",
        "pkg.models.c -> pkg.models.nested",
        "pkg.models.c -> pkg.models.nested.x",
        "pkg.models.d -> pkg.models.c",
        "pkg.models.e -> pkg.models",
    }


def test_style_rules():
    test_file = SourceFile(
        "test/x/test_a.py", "\n" * 15 + "x = 1  # why\ny = 2  # type: ignore[misc]\n"
    )
    assert [v.line for v in NoTestComments().check_file(test_file)] == [16]
    source = SourceFile(
        "earth2studio/a.py",
        "def f(*args): ...\ndef _g(**kw): ...\n"
        "class C:\n    def __call__(self, **kw): ...\n    def _h(self, *a): ...\n",
    )
    keys = [v.key for v in NoPublicVarargs().check_file(source)]
    assert keys == ["earth2studio/a.py::f", "earth2studio/a.py::C.__call__"]


@pytest.mark.parametrize(
    "line,bare",
    [
        ("x = 1  # type: ignore", True),
        ("x = 1  # type: ignore[misc]", False),
        ("x = 1  # noqa", True),
        ("x = 1  # noqa: E402", False),
        ("x = 1  # noqa:E402,F401", False),
    ],
)
def test_suppression_codes(line, bare):
    found = list(SuppressionCodes().check_file(SourceFile("a.py", line + "\n")))
    assert bool(found) is bare


def test_cli(tmp_path, capsys):
    assert main(["--list"]) == 0
    assert "E2S101" in capsys.readouterr().out
    assert main(["--select", "missing-rule"]) == 2
    root = repo(tmp_path, {"a.py": "x = 1  # noqa\n"})
    assert main(["--root", str(root), "--no-cache", "--format", "json"]) == 1
    assert '"rule": "E2S301"' in capsys.readouterr().out


def test_repository_is_clean():
    report = Engine(LINT_DIR.parents[1], jobs=None).run(registry().values())
    assert report.errors == []
    assert [v.format() for v in report.violations] == []
