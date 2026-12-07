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

import json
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
                "from .base import Model\nfrom .utils import Mixin\n"
                "from earth2studio.data import Exported\n"
                "import earth2studio.data as sources\nfrom earth2studio import data",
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

            for name in ("Helper", "utils"):
                with self.subTest(reexport=name):
                    source(
                        "earth2studio.data.one", f"from .utils import Helper as {name}"
                    )
                    source("earth2studio.data.__init__", f"from .one import {name}")
                    source("earth2studio.data.two", f"from . import {name}")
                    self.assertTrue(
                        any(
                            "earth2studio.data.two -> earth2studio.data.one" in item
                            for item in violations(root)
                        )
                    )
            source("earth2studio.data.two")

            source("earth2studio.data.provider.client", "class Client: pass")
            source("earth2studio.data.two", "from . import provider")
            self.assertTrue(
                any(
                    "earth2studio.data.two -> earth2studio.data.provider" in item
                    for item in violations(root)
                )
            )

    def test_incomplete_source_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                violations(Path(directory))

    def test_configured_roots_shared_modules_and_exact_exceptions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "example" / "sources"
            package.mkdir(parents=True)
            (package / "helpers.py").write_text("class Helper: pass")
            (package / "one.py").write_text("class One: pass")
            (package / "two.py").write_text(
                "from .helpers import Helper\nfrom .one import One"
            )
            config = root / "boundaries.json"
            settings = {
                "groups": {"sources": {"example.sources": ["helpers"]}},
                "exceptions": [["example.sources.two", "example.sources.one"]],
            }
            config.write_text(json.dumps(settings))
            self.assertEqual(violations(root, config), [])
            (package / "three.py").write_text("from .one import One")
            (package / "two.py").write_text(
                "from .helpers import Helper\nfrom .one import One\nfrom .three import One"
            )
            found = violations(root, config)
            self.assertEqual(len(found), 2)
            self.assertTrue(
                any("two -> example.sources.three" in item for item in found)
            )
            self.assertTrue(
                any("three -> example.sources.one" in item for item in found)
            )
            settings["exceptions"] = [["example.sources.*", "example.sources.one"]]
            config.write_text(json.dumps(settings))
            with self.assertRaises(ValueError):
                violations(root, config)


if __name__ == "__main__":
    unittest.main()
