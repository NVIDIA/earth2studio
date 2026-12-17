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

"""One-to-one component and pytest file layout."""

from collections.abc import Iterator
from pathlib import PurePosixPath

from e2s_lint.core import Project, Rule, Violation, register


@register
class ComponentTestLayout(Rule):
    """Require a mirrored test file for each component module and vice versa."""

    id = "E2S203"
    name = "component-test-layout"
    summary = "Model, data and IO files have exactly one mirrored test_<name>.py."
    areas = ("models/px", "models/dx", "models/da", "data", "io")

    def check(self, project: Project) -> Iterator[Violation]:
        """Check both sides of the naming contract without parsing source files."""
        paths = set(project.paths)
        for area in self.areas:
            sources = project.files((f"earth2studio/{area}/**/*.py",), ("__init__.py",))
            expected = {}
            for source in sources:
                relative = PurePosixPath(source).relative_to("earth2studio")
                test = str(
                    PurePosixPath("test") / relative.with_name(f"test_{relative.name}")
                )
                expected[test] = source
                if test not in paths:
                    yield self.violation(
                        source,
                        0,
                        f"missing dedicated test file {test}",
                        key=f"missing:{source}",
                        hint=f"put this module's tests in {test}",
                    )
            for test in project.files(
                (f"test/{area}/**/test_*.py", f"test/{area}/**/*_test.py")
            ):
                if test not in expected:
                    yield self.violation(
                        test,
                        0,
                        "test file has no matching component module",
                        key=f"unmatched:{test}",
                        hint="use only the mirrored test_<source filename>; consolidate split/shared tests",
                    )
