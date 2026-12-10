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

"""Suppression hygiene for type checkers and linters."""

from __future__ import annotations

import re
from collections.abc import Iterator

from e2s_lint.core import Rule, SourceFile, Violation, register

SUPPRESSION_RE = re.compile(
    r"#\s*(?P<kind>type:\s*ignore\b|(?:(?:ruff|flake8):\s*)?noqa\b)",
    re.IGNORECASE,
)
TYPE_CODES_RE = re.compile(
    r"[ \t]*\[\s*[a-z][a-z0-9-]*(?:\s*,\s*[a-z][a-z0-9-]*)*\s*\]"
)
NOQA_CODES_RE = re.compile(
    r":\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*(?=\s|$)", re.IGNORECASE
)


@register
class SuppressionCodes(Rule):
    """Suppressions must name the specific error codes they silence."""

    id = "E2S301"
    name = "suppression-codes"
    summary = "type: ignore and noqa comments name their error codes."
    include = ("*.py",)

    def check_file(self, file: SourceFile) -> Iterator[Violation]:
        """Yield bare ``# type: ignore`` and ``# noqa`` comments."""
        for comment in file.comments:
            for match in SUPPRESSION_RE.finditer(comment.text):
                kind = re.sub(r"\s+", " ", match.group("kind")).lower()
                codes = TYPE_CODES_RE if kind.startswith("type:") else NOQA_CODES_RE
                if codes.match(comment.text[match.end() :]):
                    continue
                example = (
                    "type: ignore[attr-defined]" if "type" in kind else "noqa: E402"
                )
                yield self.violation(
                    file.path,
                    comment.line,
                    f"bare `# {kind}`",
                    hint=f"name the codes, for example `# {example}`",
                )
