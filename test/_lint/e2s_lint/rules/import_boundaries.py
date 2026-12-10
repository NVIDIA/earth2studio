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

"""Import boundaries between model wrappers and between data sources.

Each implementation module (for example ``earth2studio.models.px.aifs``) may
import shared helpers in its category (``base``, ``utils``) but not another
implementation. Re-exports are followed statically, so importing a shared name
through another wrapper still counts as importing that wrapper.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar

from e2s_lint.core import Import, LintError, Project, Rule, Violation, register


class ImportBoundary(Rule):
    """Base for boundary rules; subclasses set ``roots``."""

    roots: ClassVar[dict[str, tuple[str, ...]]]
    index = ("earth2studio/**/*.py",)

    def owner(self, module: str) -> str | None:
        """Return the implementation that owns ``module``, if any."""
        for prefix, shared in self.roots.items():
            if module.startswith(prefix + "."):
                name = module[len(prefix) + 1 :].split(".")[0]
                if name not in shared:
                    return f"{prefix}.{name}"
        return None

    def check(self, project: Project) -> Iterator[Violation]:
        """Yield boundary violations across the package."""
        top = {prefix.split(".")[0] for prefix in self.roots}
        if not any(m.split(".")[0] in top for m in project.modules):
            return
        for prefix in self.roots:
            if not any(m.startswith(prefix + ".") for m in project.modules):
                raise LintError(f"no modules found under boundary root {prefix}")

        def scope(module: str) -> list[Import]:
            return [i for i in project.imports(module) if i.module_scope]

        def resolve(
            base: str, name: str | None, seen: frozenset = frozenset()
        ) -> set[str]:
            if (base, name) in seen:
                child = f"{base}.{name}"
                return {base, child} if child in project.packages else {base}
            seen = seen | {(base, name)}
            if name and base in project.modules:
                targets = set()
                wildcard = False
                explicit = False
                for entry in scope(base):
                    if entry.exposed == name or "*" in (name, entry.name):
                        imported = (
                            entry.name
                            if name == "*"
                            else name if entry.name == "*" else entry.name
                        )
                        targets.add(entry.base)
                        targets |= resolve(entry.base, imported, seen)
                        wildcard |= entry.name == "*"
                        explicit |= entry.exposed == name and entry.name != "*"
                if (
                    wildcard
                    and not explicit
                    and name != "*"
                    and f"{base}.{name}" in project.packages
                ):
                    targets.add(f"{base}.{name}")
                if targets:
                    return targets
            if name and f"{base}.{name}" in project.packages:
                return {f"{base}.{name}"}
            return {base}

        for module, path in sorted(project.modules.items()):
            source = self.owner(module)
            if source is None:
                continue
            for entry in project.imports(module):
                for target in {entry.base} | resolve(entry.base, entry.name):
                    key = f"{module} -> {target}"
                    if target in self.roots and (
                        entry.name is None or f"{entry.base}.{entry.name}" == target
                    ):
                        yield self.violation(
                            path,
                            entry.line,
                            f"imports category package {target}",
                            key=key,
                            hint="import shared helpers from base/utils directly",
                        )
                    destination = self.owner(target)
                    if destination and destination != source:
                        yield self.violation(
                            path,
                            entry.line,
                            f"{module} imports {target}",
                            key=key,
                            hint="move shared code to base/utils or add an exception",
                        )


@register
class ModelImportBoundary(ImportBoundary):
    """Model wrappers must not import other model wrappers."""

    id = "E2S101"
    name = "model-import-boundary"
    summary = "Model wrappers import only base/utils, not other wrappers."
    roots = {
        "earth2studio.models.px": ("base", "utils"),
        "earth2studio.models.dx": ("base", "utils"),
        "earth2studio.models.da": ("base", "utils"),
    }


@register
class DataImportBoundary(ImportBoundary):
    """Data sources must not import other data sources."""

    id = "E2S102"
    name = "data-import-boundary"
    summary = "Data sources import only shared data helpers, not other sources."
    roots = {
        "earth2studio.data": (
            "base",
            "utils",
            "utils_bufr",
            "utils_eumetsat",
            "utils_ir",
            "utils_ncep",
            "_gdal",
        ),
    }
