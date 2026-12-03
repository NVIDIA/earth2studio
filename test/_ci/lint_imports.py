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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOTS = tuple(f"earth2studio.models.{kind}" for kind in ("px", "dx", "da"))
DATA_ROOT = "earth2studio.data"
SHARED_DATA = {
    "base",
    "utils",
    "utils_bufr",
    "utils_eumetsat",
    "utils_ir",
    "utils_ncep",
    "_gdal",
}


def owner(module: str) -> tuple[str, str] | None:
    """Return the implementation boundary, excluding designated shared modules."""
    for prefix in (*MODEL_ROOTS, DATA_ROOT):
        if not module.startswith(prefix + "."):
            continue
        name = module[len(prefix) + 1 :].split(".")[0]
        shared = SHARED_DATA if prefix == DATA_ROOT else {"base", "utils"}
        if name not in shared:
            return ("data" if prefix == DATA_ROOT else "models", f"{prefix}.{name}")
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


def violations(root: Path) -> list[str]:
    """Inspect source syntax and follow re-exports without importing the package."""
    modules = {}
    for path in sorted((root / "earth2studio").rglob("*.py")):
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
        any(module.startswith(prefix + ".") for module in modules)
        for prefix in (*MODEL_ROOTS, DATA_ROOT)
    ):
        raise ValueError("Expected Earth2Studio model and data source directories")

    def resolve(base: str, name: str | None, seen: frozenset = frozenset()) -> set[str]:
        key = (base, name)
        if key in seen:
            return {base}
        seen = seen | {key}
        if name and f"{base}.{name}" in modules:
            return {f"{base}.{name}"}
        if name and base in modules:
            targets = set()
            for _, target, imported, exposed in modules[base][2]:
                if exposed == name or name == "*" or imported == "*":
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
        return {base}

    found = set()
    for module, (path, entries, _) in modules.items():
        source = owner(module)
        if source is None:
            continue
        # Category __init__ exports have no owner. Implementation package exports
        # still belong to that implementation and must respect its boundary.
        for line, base, name, _ in entries:
            # Importing a shared name through a wrapper still loads that wrapper.
            targets = {base} | resolve(base, name)
            for target in targets:
                if target in (*MODEL_ROOTS, DATA_ROOT) and (
                    name is None or f"{base}.{name}" == target
                ):
                    found.add(
                        f"{path.relative_to(root)}:{line}: import shared helpers directly, not {target}"
                    )
                destination = owner(target)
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
    args = parser.parse_args()
    try:
        found = violations(args.root.resolve())
    except (OSError, SyntaxError, ValueError) as error:
        parser.exit(2, f"Import scan incomplete: {error}\n")
    for violation in found:
        print(violation)
    print(f"Import boundaries: {len(found)} violation(s)")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
