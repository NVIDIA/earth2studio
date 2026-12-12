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

"""``output.lead_window``: window means over lead time, planned by the recipe
and applied by :class:`earth2studio.run.Pipeline`.

The window arithmetic itself is tested with the library's ``LeadWindow``; these
tests cover the config, the stream plan main.py and predownload.py share, and
the run from inference through verification to scores.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from main import run
from omegaconf import open_dict
from predownload import plan_verification_store
from predownload import run as predownload_run
from score import run as run_score
from src.campaign import build_items
from src.output import (
    lead_window,
    output_settings,
    store_path,
    stored_streams,
    stored_variables,
)
from src.runners import build_runner

from earth2studio.models.px import Persistence
from earth2studio.run import LeadWindow, PrognosticRunner
from test.conftest import VARIABLES, SeededRandom

T0 = np.datetime64("2024-01-01T00:00:00")
H6 = np.timedelta64(6, "h")
H12 = np.timedelta64(12, "h")
ENDS = np.array([H12, 2 * H12], dtype="timedelta64[ns]")
LABELS = ["t2m:mean:12h", "z500:mean:12h"]


class Counting(Persistence):
    """Persistence whose state grows by one every step, so each lead differs."""

    def _forward(self, x: xr.DataArray) -> xr.DataArray:
        y = super()._forward(x)
        y.e2s.to_torch()[0].add_(1.0)
        return y

    def step(self, y: xr.DataArray, state: None) -> tuple[xr.DataArray, None]:
        out, state = super().step(y, state)
        out.e2s.to_torch()[0].add_(1.0)
        return out, state


class StatisticRandom(SeededRandom):
    """Seeded random fields under any label, declaring native window means."""

    lexicon = SimpleNamespace(TIME_STATISTICS=("mean",))


def _window_cfg(cfg, nsteps: int = 4, **window):
    with open_dict(cfg):
        cfg.nsteps = nsteps
        cfg.output.lead_window = {"window": "12h", **window}
    return cfg


def test_lead_window_reads_the_output_block(base_cfg) -> None:
    assert lead_window(base_cfg) is None
    cfg = _window_cfg(base_cfg, method="max", ends=["12h"])
    window = lead_window(cfg)
    assert isinstance(window, LeadWindow)
    assert window.method == "max"
    with open_dict(cfg):
        cfg.output.lead_window = {"method": "mean"}
    with pytest.raises(ValueError, match="with a 'window'"):
        lead_window(cfg)
    with open_dict(cfg):
        cfg.output.lead_window = {"window": "12h", "relabel": False}
    with pytest.raises(ValueError, match="unknown keys"):
        lead_window(cfg)


def test_plan_reduces_and_relabels_every_written_stream(
    base_cfg, small_grid, data_source, fake_diagnostic
) -> None:
    cfg = _window_cfg(base_cfg)
    with open_dict(cfg):
        cfg.output.variables = ["t2m", "z500", "diag_a"]
    runner = PrognosticRunner(
        Persistence(variable=VARIABLES, domain_coords=small_grid),
        data_source,
        diagnostics={"diag": fake_diagnostic},
    )
    schemas = runner.output_coords(4 * H6)
    variables, reduction = output_settings(cfg, schemas)
    assert variables == {"forecast": VARIABLES, "diag": ["diag_a"]}
    assert set(reduction) == {"forecast", "diag"}
    stored = stored_streams(schemas, variables, reduction)
    assert stored_variables(stored) == {
        "forecast": LABELS,
        "diag": ["diag_a:mean:12h"],
    }
    for schema in stored.values():
        np.testing.assert_array_equal(schema["lead_time"].values, ENDS)

    with open_dict(cfg):
        cfg.output.lead_window = None
    variables, reduction = output_settings(cfg, schemas)
    assert reduction == {}
    assert stored_variables(stored_streams(schemas, variables, reduction)) == variables


def test_plan_rejects_partial_windows(base_cfg) -> None:
    cfg = _window_cfg(base_cfg, nsteps=3)
    schemas = build_runner(cfg).output_coords(3 * H6)
    with pytest.raises(ValueError, match="reduce stream 'forecast'"):
        stored_streams(schemas, *output_settings(cfg, schemas))


def test_main_run_stores_window_means_on_the_output_grid(base_cfg) -> None:
    cfg = _window_cfg(base_cfg)
    with open_dict(cfg):
        cfg.model._target_ = "test.test_lead_window.Counting"
        cfg.output.regrid = {
            "grid": {
                "lat": {"start": 90.0, "stop": -90.0, "num": 2},
                "lon": {"start": 0.0, "stop": 180.0, "num": 2},
            },
            "method": "nearest",
        }
    run(cfg)
    ds = xr.open_zarr(store_path(cfg), consolidated=False)
    assert sorted(ds.data_vars) == LABELS
    assert ds["t2m:mean:12h"].dims == ("time", "lead_time", "lat", "lon")
    np.testing.assert_array_equal(ds["lead_time"].values, ENDS)
    assert ds["t2m:mean:12h"].shape[-2:] == (2, 2)

    # The unreduced rollout holds the initial condition plus k at lead k * 6h,
    # so window k (leads 12k - 6h and 12k) averages to the IC plus 2k - 0.5:
    # the lead-0 initial condition enters no window.
    steps_cfg = cfg.copy()
    with open_dict(steps_cfg):
        steps_cfg.output.lead_window = None
        steps_cfg.output.path = os.path.join(cfg.output.path, "steps")
    run(steps_cfg)
    steps = xr.open_zarr(store_path(steps_cfg), consolidated=False)["t2m"]
    initial = steps.sel(lead_time=np.timedelta64(0, "h")).values
    for k, end in enumerate(ENDS, start=1):
        np.testing.assert_allclose(
            steps.sel(lead_time=end).values, initial + 2 * k, rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["t2m:mean:12h"].sel(lead_time=end).values,
            initial + 2 * k - 0.5,
            rtol=1e-6,
        )


def test_window_means_verify_under_their_labels(base_cfg) -> None:
    cfg = _window_cfg(base_cfg)
    with open_dict(cfg):
        cfg.data_source._target_ = "test.test_lead_window.StatisticRandom"
        cfg.predownload.verification.enabled = True
        cfg.scoring.lat_weights = False
    runner = build_runner(cfg, prefer_predownloaded=False)
    items = build_items(cfg, runner)
    # scoring.variables defaults to the runner's names, which the store lacks.
    with pytest.raises(ValueError, match="stored labels"):
        plan_verification_store(cfg, runner, items)

    with open_dict(cfg):
        cfg.scoring.variables = LABELS
    store = plan_verification_store(cfg, runner, items)
    assert store is not None
    assert store.variables == LABELS
    np.testing.assert_array_equal(store.times, T0 + ENDS)

    predownload_run(cfg)
    run(cfg)
    # Offline scoring names the stored labels too, not the runner's.
    with open_dict(cfg):
        cfg.scoring.variables = ["t2m", "z500"]
    with pytest.raises(ValueError, match="stored labels"):
        run_score(cfg, "cpu")
    with open_dict(cfg):
        cfg.scoring.variables = LABELS
    run_score(cfg, "cpu")
    scores = xr.open_zarr(
        store_path(cfg, str(cfg.scoring.output.store_name)), consolidated=False
    )
    assert sorted(scores.data_vars) == [f"rmse__{label}" for label in LABELS]
    np.testing.assert_array_equal(scores["lead_time"].values, ENDS)
    assert np.isfinite(scores["rmse__t2m:mean:12h"].values).all()
