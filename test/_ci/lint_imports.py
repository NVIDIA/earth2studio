# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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

"""Lint direct imports between model wrappers and between data sources, without execution."""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("import_boundaries.json")


def load_config(path: Path) -> dict:
    """Load boundary groups and exact, line-independent import exceptions."""
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or set(config) != {"groups", "exceptions"}:
        raise ValueError("Expected groups and exceptions in import boundary config")
    if not isinstance(config["groups"], dict) or not config["groups"]:
        raise ValueError("Expected nonempty boundary groups")
    for roots in config["groups"].values():
        if not isinstance(roots, dict) or not roots:
            raise ValueError("Expected roots mapped to shared module names")
        for prefix, shared in roots.items():
            if not all(part.isidentifier() for part in prefix.split(".")) or not (
                isinstance(shared, list)
                and all(
                    isinstance(name, str) and name.isidentifier() for name in shared
                )
            ):
                raise ValueError("Invalid boundary root or shared module name")
    if not isinstance(config["exceptions"], list) or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(
            isinstance(module, str)
            and all(part.isidentifier() for part in module.split("."))
            for module in pair
        )
        for pair in config["exceptions"]
    ):
        raise ValueError("Exceptions must be exact source/target module pairs")
    return config


def owner(module: str, groups: dict) -> tuple[str, str] | None:
    """Return the implementation boundary, excluding designated shared modules."""
    for group, roots in groups.items():
        for prefix, shared in roots.items():
            if not module.startswith(prefix + "."):
                continue
            name = module[len(prefix) + 1 :].split(".")[0]
            if name not in shared:
                return (group, f"{prefix}.{name}")
    return None


def imports(tree: ast.AST, package: str, *, module_scope: bool = False):
    """Resolve absolute and relative import statements, including local/type-only ones."""
    pending = [tree]
    while pending:
        node = pending.pop()
        if module_scope and isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, None, alias.asname or alias.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                if node.level > len(parts):
                    raise ValueError("Relative import escapes package")
                base = ".".join(
                    parts[: len(parts) - node.level + 1] + ([base] if base else [])
                )
            for alias in node.names:
                yield node.lineno, base, alias.name, alias.asname or alias.name


def violations(root: Path, config_path: Path = CONFIG) -> list[str]:
    """Inspect source syntax and follow re-exports without importing the package."""
    config = load_config(config_path)
    groups = config["groups"]
    roots = {prefix for prefixes in groups.values() for prefix in prefixes}
    exceptions = {tuple(pair) for pair in config["exceptions"]}
    modules = {}
    paths = {
        path
        for package in {prefix.split(".")[0] for prefix in roots}
        for path in (root / package).rglob("*.py")
    }
    for path in sorted(paths):
        relative = path.relative_to(root).with_suffix("")
        parts = relative.parts
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        package = module if is_package else module.rpartition(".")[0]
        tree = ast.parse(path.read_bytes())
        modules[module] = (
            path,
            list(imports(tree, package)),
            list(imports(tree, package, module_scope=True)),
        )
    if not modules or not all(
        any(module.startswith(prefix + ".") for module in modules) for prefix in roots
    ):
        raise ValueError(
            "Expected source directories for every configured boundary root"
        )
    packages = set(modules) | {
        module.rsplit(".", depth)[0]
        for module in modules
        for depth in range(1, module.count(".") + 1)
    }

    def resolve(base: str, name: str | None, seen: frozenset = frozenset()) -> set[str]:
        key = (base, name)
        if key in seen:
            return {base}
        seen = seen | {key}
        if name and base in modules:
            targets = set()
            for _, target, imported, exposed in modules[base][2]:
                if exposed == name or name == "*" or imported == "*":
                    targets.add(target)
                    targets.update(
                        resolve(
                            target,
                            (
                                imported
                                if name == "*"
                                else name if imported == "*" else imported
                            ),
                            seen,
                        )
                    )
            if targets:
                return targets
        if name and f"{base}.{name}" in packages:
            return {f"{base}.{name}"}
        return {base}

    found = set()
    for module, (path, entries, _) in modules.items():
        source = owner(module, groups)
        if source is None:
            continue
        # Category __init__ exports have no owner. Implementation package exports
        # still belong to that implementation and must respect its boundary.
        for line, base, name, _ in entries:
            # Importing a shared name through a wrapper still loads that wrapper.
            targets = {base} | resolve(base, name)
            for target in targets:
                if (module, target) in exceptions:
                    continue
                if target in groups[source[0]] and (
                    name is None or f"{base}.{name}" == target
                ):
                    found.add(
                        f"{path.relative_to(root)}:{line}: import shared helpers directly, not {target}"
                    )
                destination = owner(target, groups)
                if (
                    destination
                    and destination[0] == source[0]
                    and destination != source
                ):
                    found.add(f"{path.relative_to(root)}:{line}: {module} -> {target}")
    return sorted(found)


def main() -> int:
    """Print violations and return a lint exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    try:
        found = violations(args.root.resolve(), args.config)
    except (OSError, SyntaxError, ValueError) as error:
        parser.exit(2, f"Import scan incomplete: {error}\n")
    for violation in found:
        print(violation)
    print(f"Import boundaries: {len(found)} violation(s)")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
