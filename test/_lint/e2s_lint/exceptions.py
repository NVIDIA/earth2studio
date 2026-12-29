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

"""Per-rule exception and baseline files: ``test/_lint/exceptions/<ID>.toml``.

```toml
[[exception]]
key = "earth2studio.models.px.aifs2 -> earth2studio.models.px.aifs"
reason = "AIFS v2 reuses the AIFS wrapper."

[baseline]
"earth2studio/models/px/foo.py" = 3
```

Exceptions waive findings by exact ``Violation.key`` and need a reason. Baselines
allow up to ``count`` findings per path while existing debt is paid down; counts
may only shrink. Stale entries are reported so the files stay accurate.
"""

from __future__ import annotations

import json
import tomllib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from e2s_lint.core import LintError, Violation


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


@dataclass
class RuleExceptions:
    """Exceptions and baseline counts for one rule."""

    rule: str
    exceptions: dict[str, str] = field(default_factory=dict)
    baseline: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, directory: Path, rule: str) -> RuleExceptions:
        """Load ``<directory>/<rule>.toml``; missing files mean no exceptions."""
        path = directory / f"{rule}.toml"
        if not path.is_file():
            return cls(rule)
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise LintError(f"{path}: {e}") from e
        unknown = set(data) - {"exception", "baseline"}
        if unknown:
            raise LintError(f"{path}: unknown tables {sorted(unknown)}")
        out = cls(rule)
        entries = data.get("exception", [])
        baseline = data.get("baseline", {})
        if not isinstance(entries, list) or any(
            not isinstance(e, dict) for e in entries
        ):
            raise LintError(f"{path}: expected [[exception]] tables")
        if not isinstance(baseline, dict):
            raise LintError(f"{path}: expected a [baseline] table")
        for entry in entries:
            key, reason = entry.get("key"), entry.get("reason")
            if set(entry) != {"key", "reason"} or not (
                isinstance(key, str)
                and key.strip()
                and isinstance(reason, str)
                and reason.strip()
            ):
                raise LintError(f"{path}: exceptions need only a key and a reason")
            if key in out.exceptions:
                raise LintError(f"{path}: duplicate exception {key!r}")
            out.exceptions[key] = reason
        for key, count in baseline.items():
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise LintError(f"{path}: baseline {key!r} must be a positive int")
            out.baseline[key] = count
        return out

    def apply(
        self, violations: Iterable[Violation], selected: set[str] | None
    ) -> list[Violation]:
        """Drop waived findings and report stale exceptions or baselines.

        Args:
            violations: Findings for this rule.
            selected: Paths in a restricted run, or ``None`` for a full run. Stale
                exception keys are only checked on full runs.
        """
        found = [v for v in violations if v.key not in self.exceptions]
        counts = Counter(v.path for v in found)
        out = [v for v in found if counts[v.path] > self.baseline.get(v.path, 0)]
        source = f"test/_lint/exceptions/{self.rule}.toml"
        if selected is None:
            seen = {v.key for v in violations}
            out.extend(
                Violation(
                    source,
                    0,
                    self.rule,
                    f"stale exception {key!r}",
                    key=f"stale:{key}",
                    hint="remove the entry",
                )
                for key in sorted(self.exceptions.keys() - seen)
            )
        for path, allowed in sorted(self.baseline.items()):
            if selected is not None and path not in selected:
                continue
            if counts[path] < allowed:
                out.append(
                    Violation(
                        source,
                        0,
                        self.rule,
                        f"baseline for {path} is {allowed} but only "
                        f"{counts[path]} finding(s) remain",
                        key=f"stale:{path}",
                        hint="run with --update-baseline",
                    )
                )
        return out

    def updated(self, violations: Iterable[Violation]) -> RuleExceptions:
        """Shrink existing allowances without accepting new paths or findings."""
        found = Counter(v.path for v in violations if v.key not in self.exceptions)
        baseline = {p: min(n, found[p]) for p, n in self.baseline.items() if found[p]}
        return RuleExceptions(self.rule, dict(self.exceptions), baseline)

    def dump(self) -> str:
        """Serialize to TOML."""
        lines = []
        for key, reason in sorted(self.exceptions.items()):
            lines += [
                "[[exception]]",
                f"key = {_toml_string(key)}",
                f"reason = {_toml_string(reason)}",
                "",
            ]
        if self.baseline:
            lines.append("[baseline]")
            lines += [
                f"{_toml_string(p)} = {c}" for p, c in sorted(self.baseline.items())
            ]
            lines.append("")
        return "\n".join(lines).rstrip("\n") + "\n"
