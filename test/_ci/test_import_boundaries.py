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

"""Exercise import boundaries with real source trees, without model dependencies."""

import tempfile
import unittest
from pathlib import Path

from lint_imports import violations


class ImportBoundariesTest(unittest.TestCase):
    def test_shared_imports_and_implementation_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def source(module, text=""):
                path = root.joinpath(*module.split(".")).with_suffix(".py")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

            for category in ("px", "dx", "da"):
                source(f"earth2studio.models.{category}.base", "class Model: pass")
                source(f"earth2studio.models.{category}.utils", "class Mixin: pass")
                source(f"earth2studio.models.{category}.one", "class One: pass")
            source("earth2studio.data.base", "class Source: pass")
            source(
                "earth2studio.data.utils",
                "def helper():\n    from .one import helper\n"
                "class Helper:\n    from .one import Helper\n"
                "async def async_helper():\n    from .one import async_helper",
            )
            source("earth2studio.data.one", "class One: pass")
            source("earth2studio.data.__init__", "from .one import One as Exported")
            source("earth2studio.models.px.__init__", "from .one import One")
            source(
                "earth2studio.models.px.one",
                "from .utils import Mixin\nclass One: pass",
            )
            source(
                "earth2studio.models.px.two",
                "from .base import Model\nfrom .utils import Mixin\nfrom earth2studio.data import Exported",
            )
            source(
                "earth2studio.data.two",
                "from .base import Source\nfrom .utils import helper, Helper, async_helper",
            )
            self.assertEqual(violations(root), [])

            cases = [
                (
                    "earth2studio.models.px.two",
                    "from .one import Mixin",
                    "earth2studio.models.px.one",
                ),
                (
                    "earth2studio.models.px.two",
                    "from .one import One",
                    "earth2studio.models.px.one",
                ),
                (
                    "earth2studio.models.dx.two",
                    "from ..px.one import One",
                    "earth2studio.models.px.one",
                ),
                (
                    "earth2studio.models.da.two",
                    "def load():\n    from earth2studio.models.dx.one import One",
                    "earth2studio.models.dx.one",
                ),
                (
                    "earth2studio.data.two",
                    "from earth2studio.data import Exported",
                    "earth2studio.data.one",
                ),
                (
                    "earth2studio.models.px.two",
                    "from earth2studio.models.px import One",
                    "earth2studio.models.px.one",
                ),
                (
                    "earth2studio.data.two",
                    "if TYPE_CHECKING:\n    from .one import One",
                    "earth2studio.data.one",
                ),
            ]
            for module, text, target in cases:
                with self.subTest(module=module, text=text):
                    source(module, text)
                    self.assertTrue(
                        any(
                            f"{module} -> {target}" in item for item in violations(root)
                        )
                    )
                    source(module)

    def test_incomplete_source_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                violations(Path(directory))


if __name__ == "__main__":
    unittest.main()
