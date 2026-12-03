# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
            source("earth2studio.data.utils", "def helper(): pass")
            source("earth2studio.data.one", "class One: pass")
            source("earth2studio.data.__init__", "from .one import One as Exported")
            source("earth2studio.models.px.__init__", "from .one import One")
            source(
                "earth2studio.models.px.two",
                "from .base import Model\nfrom .utils import Mixin\nfrom earth2studio.data import Exported",
            )
            source(
                "earth2studio.data.two",
                "from .base import Source\nfrom .utils import helper",
            )
            self.assertEqual(violations(root), [])

            cases = [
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
