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

import json
import subprocess
import sys
from pathlib import Path

import pytest

LINT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LINT_DIR))

from e2s_lint import (  # noqa: E402
    Engine,
    LintError,
    Rule,
    SourceFile,
    glob_match,
    register,
    registry,
)
from e2s_lint.cli import _cache_path, main  # noqa: E402
from e2s_lint.exceptions import RuleExceptions  # noqa: E402
from e2s_lint.rules.import_boundaries import ImportBoundary  # noqa: E402
from e2s_lint.rules.style import NoPublicVarargs, NoTestComments  # noqa: E402
from e2s_lint.rules.suppressions import SuppressionCodes  # noqa: E402
from e2s_lint.rules.test_layout import ComponentTestLayout  # noqa: E402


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
    assert lint(root, [FlagTodo], ["."]).violations == lint(root, [FlagTodo]).violations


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
    cache = tmp_path / ".cache/results.json"
    serial = lint(root, [FlagTodo], cache=cache)
    assert serial.checked == 64 and len(serial.violations) == 32
    warm = lint(root, [FlagTodo], cache=cache)
    assert warm.checked == 0 and warm.violations == serial.violations
    assert lint(root, [FlagTodo], ["src/m1.py"], cache=cache).checked == 0
    assert lint(root, [FlagTodo], cache=cache).checked == 0
    (root / "src/m63.py").unlink()
    lint(root, [FlagTodo], ["src/m1.py"], cache=cache)
    assert "src/m63.py" not in json.loads(cache.read_text())["entries"]
    (root / "src/m63.py").write_text("# TODO\n")
    (root / "src/m0.py").write_text("# TODO\n")
    assert lint(root, [FlagTodo], cache=cache).checked == 2
    parallel = Engine(root, root / "exceptions", None, jobs=4).run([FlagTodo])
    assert len(parallel.violations) == 33
    data = json.loads(cache.read_text())
    data["entries"]["src/m0.py"]["violations"] = {"E2S900": [{"line": "bad"}]}
    cache.write_text(json.dumps(data))
    rebuilt = lint(root, [FlagTodo], cache=cache)
    assert rebuilt.checked == 1 and rebuilt.violations == parallel.violations
    cache.write_bytes(b"\x80\x04not a JSON cache")
    assert lint(root, [FlagTodo], cache=cache).checked == 64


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
    waivers = RuleExceptions("E2S900", {"k📝\x7f": "why 📝\x7f"}, {"a📝\x7f.py": 3})
    (tmp_path / "E2S900.toml").write_text(waivers.dump())
    assert RuleExceptions.load(tmp_path, "E2S900") == waivers


@pytest.mark.parametrize(
    "text",
    [
        '[exception]\nkey = "a"\nreason = "why"\n',
        'exception = ["a"]\n',
        "baseline = [1]\n",
        'baseline = "a"\n',
    ],
)
def test_malformed_exception_containers(tmp_path, text, capsys):
    path = tmp_path / "test/_lint/exceptions/E2S301.toml"
    write(tmp_path, {str(path.relative_to(tmp_path)): text})
    with pytest.raises(LintError, match=str(path)):
        RuleExceptions.load(path.parent, "E2S301")
    assert main(["--root", str(tmp_path), "--select", "E2S301", "--no-cache"]) == 2
    assert str(path) in capsys.readouterr().err


def test_baseline_updates_only_shrink(tmp_path):
    root = repo(
        tmp_path,
        {
            "a.py": "x = 1  # noqa\n" * 2,
            "b.py": "x = 1  # noqa\n",
            "c.py": "x = 1  # noqa\n",
            "gone.py": "x = 1\n",
        },
    )
    args = ["--root", str(root), "--select", "E2S301", "--update-baseline"]
    assert main(args) == 1
    directory = root / "test/_lint/exceptions"
    assert not (directory / "E2S301.toml").exists()
    waivers = RuleExceptions("E2S301", baseline={"a.py": 1, "b.py": 2, "gone.py": 1})
    write(root, {"test/_lint/exceptions/E2S301.toml": waivers.dump()})
    assert main(args) == 1
    assert RuleExceptions.load(directory, "E2S301").baseline == {"a.py": 1, "b.py": 1}
    (root / "a.py").write_text("x = 1  # noqa\n")
    (root / "c.py").unlink()
    assert main(args) == 0


def test_register_validation(monkeypatch):
    monkeypatch.setattr("e2s_lint.core._REGISTRY", {})

    class BadId(FlagTodo):
        id = "X1"

    class BadName(FlagTodo):
        name = "Bad Name"

    with pytest.raises(ValueError):
        register(BadId)
    with pytest.raises(ValueError):
        register(BadName)
    first = type("SameName", (FlagTodo,), {"__module__": "rules.first"})
    register(first)
    assert register(first) is first
    for attrs in ({"name": "other-name"}, {"id": "E2S999"}):
        second = type("SameName", (FlagTodo,), {"__module__": "rules.second", **attrs})
        with pytest.raises(ValueError, match="duplicates"):
            register(second)


def test_registry_rules_are_well_formed():
    rules = registry()
    assert rules and len({r.name for r in rules.values()}) == len(rules)
    assert all(r.summary for r in rules.values())


@pytest.mark.parametrize("area", ComponentTestLayout.areas)
def test_component_test_layout(tmp_path, area):
    source = f"earth2studio/{area}/cbottle.py"
    test = f"test/{area}/test_cbottle.py"
    root = repo(tmp_path, {source: "", test: ""})
    assert lint(root, [ComponentTestLayout]).violations == []
    split = f"test/{area}/test_cbottle_package.py"
    write(root, {split: ""})
    assert {v.key for v in lint(root, [ComponentTestLayout]).violations} == {
        f"unmatched:{split}"
    }
    (root / test).unlink()
    assert {v.key for v in lint(root, [ComponentTestLayout]).violations} == {
        f"missing:{source}",
        f"unmatched:{split}",
    }


def test_component_test_layout_shared_and_wrong_directory(tmp_path):
    root = repo(
        tmp_path,
        {
            "earth2studio/models/px/a.py": "",
            "earth2studio/models/dx/a.py": "",
            "earth2studio/models/px/b.py": "",
            "test/models/px/test_a.py": "",
            "test/models/px/test_combined.py": "",
            "test/models/px/b_test.py": "",
        },
    )
    assert {v.key for v in lint(root, [ComponentTestLayout]).violations} == {
        "missing:earth2studio/models/dx/a.py",
        "missing:earth2studio/models/px/b.py",
        "unmatched:test/models/px/test_combined.py",
        "unmatched:test/models/px/b_test.py",
    }


def test_component_test_layout_nested_and_helpers(tmp_path):
    root = repo(
        tmp_path,
        {
            "earth2studio/io/nested/__init__.py": "",
            "earth2studio/io/nested/_helper.py": "",
            "test/io/nested/test__helper.py": "",
            "test/io/nested/conftest.py": "",
            "test/io/nested/fixtures.py": "",
            "earth2studio/models/nn/network.py": "",
            "earth2studio/models/auto/package.py": "",
        },
    )
    assert lint(root, [ComponentTestLayout]).violations == []
    (root / "earth2studio/io/nested/_helper.py").unlink()
    assert {v.key for v in lint(root, [ComponentTestLayout]).violations} == {
        "unmatched:test/io/nested/test__helper.py"
    }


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
    (root / "pkg/models/b.py").write_text("from . import a\n")
    before = {v.key for v in lint(root, [Boundary]).violations}
    (root / "pkg/models/__init__.py").write_text("from . import a\n")
    assert {v.key for v in lint(root, [Boundary]).violations} == before
    assert "pkg.models.b -> pkg.models.a" in before
    (root / "pkg/models/__init__.py").write_text("from .base import *\n")
    (root / "pkg/models/base.py").write_text("SHARED = 1\n")
    assert {v.key for v in lint(root, [Boundary]).violations} == before
    (root / "pkg/models/__init__.py").write_text(
        "from .base import *\nfrom .base import SHARED as a\n"
    )
    assert {v.key for v in lint(root, [Boundary]).violations} == before - {
        "pkg.models.b -> pkg.models.a"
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
    "header",
    [
        "",
        "\n\n",
        "# SPDX-License-Identifier: Apache-2.0\n",
        "\n".join(Path(__file__).read_text().splitlines()[:3]) + "\n",
        "\n".join(Path(__file__).read_text().splitlines()[:15]) + "\n",
        ("\n".join(Path(__file__).read_text().splitlines()[:15]) + "\n").replace(
            "# http:", "#     http:"
        ),
    ],
)
def test_comments_after_actual_license(header):
    source = SourceFile("test/test_a.py", header + "import os  # explanation\n")
    assert [v.line for v in NoTestComments().check_file(source)] == [
        header.count("\n") + 1
    ]


def test_conditional_public_functions():
    source = SourceFile(
        "earth2studio/a.py",
        """
if True:
    def load(**kwargs): ...
else:
    async def fallback(*args): ...
try:
    pass
except ImportError:
    def optional(**kwargs): ...
finally:
    def cleanup(*args): ...
with context():
    class Public:
        if True:
            def method(self, **kwargs): ...
class _Private:
    if True:
        def hidden(*args): ...
def outer():
    if True:
        def local(*args): ...
match value:
    case 0:
        def matched(*args): ...
""",
    )
    assert [v.key.split("::")[1] for v in NoPublicVarargs().check_file(source)] == [
        "load",
        "fallback",
        "optional",
        "cleanup",
        "Public.method",
        "matched",
    ]


@pytest.mark.parametrize(
    "line,bare",
    [
        ("x = 1  # type: ignore", True),
        ("x = 1  # type: ignore[misc]", False),
        ("x = 1  # noqa", True),
        ("x = 1  # noqa: E402", False),
        ("x = 1  # noqa:E402,F401", False),
        ("# type: ignore[]", True),
        ("# type: ignore[  ]", True),
        ("# type: ignore: E402", True),
        ("# noqa[]", True),
        ("# noqa[E402]", True),
        ("# NOQA", True),
        ("# ruff: noqa", True),
        ("# flake8: noqa", True),
        ("# ruff: noqa: E402", False),
        ("# FLAKE8: NOQA: F401, E402", False),
        ("# type: ignore[attr-defined, misc]", False),
        ("# type: ignore [assignment]", False),
        ("# type: ignore\t[misc]", False),
        ("# type: ignore []", True),
    ],
)
def test_suppression_codes(line, bare):
    found = list(SuppressionCodes().check_file(SourceFile("a.py", line + "\n")))
    assert bool(found) is bare


def test_cli(tmp_path, capsys, monkeypatch):
    assert main(["--list"]) == 0
    assert "E2S101" in capsys.readouterr().out
    assert main(["--select", "missing-rule"]) == 2
    root = repo(tmp_path, {"a.py": "x = 1  # noqa\n"})
    assert main(["--root", str(root), "--no-cache", "--format", "json"]) == 1
    assert '"rule": "E2S301"' in capsys.readouterr().out
    monkeypatch.chdir(root)
    args = ["--root", str(root), "--select", "E2S301", "--no-cache"]
    assert main([*args, "."]) == 1
    assert main([*args, str(root)]) == 1
    monkeypatch.setattr("e2s_lint.cli.changed_files", lambda root, base: ["a.py"])
    assert main([*args, ".", "--changed", "HEAD"]) == 1
    monkeypatch.setattr("e2s_lint.cli.changed_files", lambda root, base: [])
    assert main([*args, ".", "--changed", "HEAD"]) == 0


def test_repository_is_clean():
    report = Engine(LINT_DIR.parents[1], jobs=None).run(registry().values())
    assert report.errors == []
    assert [v.format() for v in report.violations] == []


def test_cli_ignores_checkout_cache(tmp_path, monkeypatch):
    root = repo(tmp_path / "checkout", {"a.py": "x = 1  # noqa\n"})
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    supplied = root / ".cache/e2s_lint/results.json"
    Engine(root, cache_path=supplied).run([SuppressionCodes])
    data = json.loads(supplied.read_text())
    data["entries"]["a.py"]["violations"]["E2S301"] = []
    supplied.write_text(json.dumps(data))
    assert Engine(root, cache_path=supplied).run([SuppressionCodes]).violations == []
    args = ["--root", str(root), "--select", "E2S301"]
    assert main(args) == 1
    cache = _cache_path(root)
    assert cache.is_file() and not cache.is_relative_to(root)
    assert cache != _cache_path(tmp_path / "other")
    warm = Engine(root, cache_path=cache).run([SuppressionCodes])
    assert warm.checked == 0 and len(warm.violations) == 1
    for env in ("CI", "GITHUB_ACTIONS"):
        monkeypatch.setenv(env, "true")
        assert _cache_path(root) is None
        assert main(args) == 1
        monkeypatch.delenv(env)
    monkeypatch.setattr(Path, "home", lambda: root)
    assert _cache_path(root) is None


def test_invalid_scan_root(tmp_path, capsys):
    for root in (tmp_path / "missing", tmp_path / "file"):
        if root.name == "file":
            root.write_text("not a directory")
        assert main(["--root", str(root)]) == 2
        assert str(root) in capsys.readouterr().err
        assert Engine(root).run([SuppressionCodes]).errors
    assert not (tmp_path / "missing").exists()


def test_unicode_waiver_update(tmp_path):
    root = repo(tmp_path, {"a📝.py": "x = 1  # noqa\n"})
    directory = root / "test/_lint/exceptions"
    waivers = RuleExceptions("E2S301", {"a📝.py": "Existing debt 📝\x7f"})
    write(root, {"test/_lint/exceptions/E2S301.toml": waivers.dump()})
    assert (
        main(
            [
                "--root",
                str(root),
                "--select",
                "E2S301",
                "--update-baseline",
                "--no-cache",
            ]
        )
        == 0
    )
    assert RuleExceptions.load(directory, "E2S301") == waivers


@pytest.mark.parametrize("operation", ["mkdir", "open", "replace"])
@pytest.mark.parametrize("source, expected", [("x = 1  # noqa\n", 1), ("x = 1\n", 0)])
def test_cache_write_failure(
    tmp_path, monkeypatch, capsys, operation, source, expected
):
    root = repo(tmp_path / "checkout", {"a.py": source})
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    original = getattr(Path, operation)

    def denied(path, *args, **kwargs):
        if path.is_relative_to(home):
            raise PermissionError("read-only cache")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, operation, denied)
    assert main(["--root", str(root), "--select", "E2S301"]) == expected
    output = capsys.readouterr()
    assert "warning: cannot write lint cache" in output.err
    assert ("E2S301" in output.out) == bool(expected)
    assert not list(home.rglob("*.tmp"))
