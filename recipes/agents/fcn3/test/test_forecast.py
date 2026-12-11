# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Request and failure contracts, plus an opt-in real FCN3 integration check."""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


class ForecastContractTest(unittest.TestCase):
    """Exercise cheap validation and artifact lifecycle without inference dependencies."""

    def test_reject_invalid_requests(self) -> None:
        """Invalid scientific requests fail before importing the execution stack."""
        for kwargs in (
            {"hours": 7},
            {"hours": 0},
            {"hours": 6.0},
            {"members": 0},
            {"batch_size": 2},
            {"seed": -1},
            {"variables": ("tp",)},
            {"variables": ("t2m", "t2m")},
            {"variables": ()},
            {"device": "cuda:bad"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                main.Request(time="2024-01-01", **kwargs)
        with self.assertRaises(ValueError):
            main.Request(time="2024-01-01T00:30:00Z")

    def test_utc_and_storage_plan(self) -> None:
        """Equivalent UTC initialization and initialization-inclusive storage are explicit."""
        request = main.Request(
            time="2024-01-01T02:00:00+02:00", hours=6, members=2, variables=("t2m",)
        )
        plan = request.plan()
        self.assertEqual(request.time, "2024-01-01T00:00:00")
        self.assertEqual(plan["lead_hours"], [0, 6])
        self.assertEqual(plan["estimated_uncompressed_bytes"], 2 * 2 * 721 * 1440 * 4)

    def test_discovery_matches_checkout(self) -> None:
        """Catch drift in the dependency-free variable catalog against actual FCN3 source."""
        root = Path(main.__file__).resolve().parents[3]
        tree = ast.parse((root / "earth2studio/models/px/fcn3.py").read_text())
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)]
        variable_node = next(
            node.value
            for node in assignments
            if any(
                isinstance(t, ast.Name) and t.id == "VARIABLES" for t in node.targets
            )
        )
        self.assertEqual(tuple(ast.literal_eval(variable_node)), main.VARIABLES)

    def test_existing_output_is_preserved(self) -> None:
        """A repeated request cannot overwrite an existing forecast directory."""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(main, "execute") as execute,
        ):
            output = Path(directory)
            marker = output / "keep.txt"
            marker.write_text("existing forecast")
            with self.assertRaises(FileExistsError):
                main.run(main.Request(time="2024-01-01"), output)
            execute.assert_not_called()
            self.assertEqual(marker.read_text(), "existing forecast")

    def test_failure_receipt_preserves_partial_artifacts(self) -> None:
        """Both failure and interruption leave honest receipts and preserve partial data."""
        for error, status in (
            (RuntimeError("GPU failed"), "failed"),
            (KeyboardInterrupt(), "interrupted"),
        ):
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as directory,
            ):
                output = Path(directory) / "run"

                def fail(request: main.Request, store: Path) -> None:
                    store.mkdir()
                    (store / "partial").write_text("incomplete")
                    raise error

                with (
                    patch.object(main, "execute", side_effect=fail),
                    self.assertRaises(type(error)),
                ):
                    main.run(main.Request(time="2024-01-01"), output)
                receipt = main.inspect(output)
                self.assertEqual(receipt["status"], status)
                self.assertNotIn("dataset", receipt)
                self.assertTrue((output / "forecast.zarr/partial").exists())


@unittest.skipUnless(
    os.environ.get("FCN3_SMOKE") == "1", "Set FCN3_SMOKE=1 for real GPU inference"
)
class FCN3SmokeTest(unittest.TestCase):
    """Opt-in actual model, source, workflow, and Zarr integration."""

    def test_six_hour_forecast(self) -> None:
        """Check real output coordinates, lead times, and finite forecast values."""
        import numpy as np
        import xarray as xr

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "forecast"
            receipt = main.run(
                main.Request(time="2024-01-01T00:00:00Z", hours=6, variables=("t2m",)),
                output,
            )
            self.assertEqual(receipt["status"], "complete")
            with xr.open_zarr(
                output / "forecast.zarr", consolidated=False, chunks=None
            ) as ds:
                self.assertEqual(ds.t2m.dims, ("time", "lead_time", "lat", "lon"))
                self.assertEqual(ds.t2m.shape, (1, 2, 721, 1440))
                np.testing.assert_array_equal(
                    ds.lead_time.values, np.array([0, 6], dtype="timedelta64[h]")
                )
                self.assertTrue(np.isfinite(ds.t2m.isel(lead_time=1).values).all())
            persisted = json.loads((output / "manifest.json").read_text())
            self.assertEqual(persisted["status"], "complete")
            self.assertIn("dataset", main.inspect(output))
