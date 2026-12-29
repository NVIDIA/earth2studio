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

"""Tests for online scoring on the library Pipeline hooks.

Everything runs on CPU in a single process with analytic fields: a
deterministic source whose value is an affine function of time, latitude,
longitude and variable, so the expected statistics follow by hand.  The
two-rank gloo test at the end launches ``torchrun`` on this file; setting
``E2S_EVAL_SKIP_MULTIRANK`` skips it.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr
from omegaconf import DictConfig, open_dict

RECIPE_DIR = Path(__file__).resolve().parents[1]
if str(RECIPE_DIR) not in sys.path:  # torchrun runs this file as a script
    sys.path.insert(0, str(RECIPE_DIR))

from src.campaign import build_items, order_for_groups  # noqa: E402
from src.online import (  # noqa: E402
    EnsembleGroup,
    FieldCache,
    GroupComm,
    MultiRefScorer,
    OnlineRun,
    OnlineScorer,
    PairwiseExchange,
    VariableScorer,
    _abs_diff_weighted_sum,
    _ParallelZarrBackend,
    _sorted_pair_sum,
    build_group_comm,
    build_statistics,
    check_verification_coverage,
    crps_kernel_for,
    finalize_online_stats,
    finalize_stats,
    group_for_rank,
    named_store_filename,
    online_enabled,
    open_stats_store,
    order_items,
    parse_online_settings,
    plan_groups,
    split_read_units,
    stats_array_groups,
    variable_family,
    verification_source_names,
)
from src.output import (  # noqa: E402
    build_regridders,
    progress_path,
    progress_tags,
    stream_variables,
)
from src.regions import build_spatial_weights  # noqa: E402
from src.runners import build_runner  # noqa: E402

from earth2studio.grids import LatLonGrid  # noqa: E402
from earth2studio.run import Pipeline, ProgressStore, WorkItem  # noqa: E402
from earth2studio.run.work import (  # noqa: E402
    MANIFEST_NAME,
    distribute_work,
    work_items,
)
from test.conftest import SMALL_LAT, SMALL_LON, VARIABLES, compose_cfg  # noqa: E402

T0 = np.datetime64("2024-01-01T00:00:00", "s")
T1 = np.datetime64("2024-01-02T00:00:00", "s")
LEADS = np.array([0, 6, 12], dtype="timedelta64[h]").astype("timedelta64[ns]")
GRID = LatLonGrid(SMALL_LAT, SMALL_LON)
SPATIAL: OrderedDict = OrderedDict([("lat", SMALL_LAT), ("lon", SMALL_LON)])
N_POINTS = SMALL_LAT.size * SMALL_LON.size


# ---------------------------------------------------------------------------
# Analytic data
# ---------------------------------------------------------------------------


def analytic_field(
    time: np.datetime64,
    variables: list[str],
    offset: float = 0.0,
    rate_per_hour: float = 0.0,
) -> np.ndarray:
    """``offset + rate * hours since T0 + 10 * variable index + lat/100 + lon/1000``."""
    hours = float(
        (np.datetime64(time, "ns") - np.datetime64(T0, "ns")) / np.timedelta64(1, "h")
    )
    lat = SMALL_LAT[:, None] / 100.0
    lon = SMALL_LON[None, :] / 1000.0
    return np.stack(
        [
            offset
            + rate_per_hour * hours
            + 10.0 * (VARIABLES.index(v) if v in VARIABLES else 0)
            + lat
            + lon
            for v in variables
        ]
    ).astype(np.float32)


class FixedSource:
    """Deterministic data source on the small grid, importable by Hydra.

    Parameters
    ----------
    offset : float, optional
        Constant added to every value, by default 0
    rate_per_hour : float, optional
        Linear trend per hour since ``T0``, by default 0
    """

    def __init__(self, offset: float = 0.0, rate_per_hour: float = 0.0) -> None:
        self.offset = float(offset)
        self.rate_per_hour = float(rate_per_hour)
        self.calls: list[np.ndarray] = []

    def __call__(self, time, variable) -> xr.DataArray:
        times = np.atleast_1d(np.asarray(time, dtype="datetime64[ns]"))
        variables = [str(v) for v in np.atleast_1d(np.asarray(variable))]
        self.calls.append(times)
        data = np.stack(
            [
                analytic_field(t, variables, self.offset, self.rate_per_hour)
                for t in times
            ]
        )
        return xr.DataArray(
            data,
            dims=("time", "variable", "lat", "lon"),
            coords={
                "time": times,
                "variable": variables,
                "lat": SMALL_LAT,
                "lon": SMALL_LON,
            },
        )

    async def fetch(self, time, variable) -> xr.DataArray:
        return self(time, variable)


class IndexSource:
    """Source whose field for a variable is ``10 * its index in names`` plus lat/lon.

    Parameters
    ----------
    names : list[str]
        Every variable it serves; the index makes each field distinct.
    units : list[list[str]] | None, optional
        Returned by ``read_units`` when given, by default None
    fail : np.datetime64 | None, optional
        A valid time whose read raises, by default None
    delay : float, optional
        Seconds each call sleeps, by default 0
    lon_first : bool, optional
        Return ``lon`` before ``lat``, by default False
    """

    def __init__(
        self, names, units=None, fail=None, delay=0.0, lon_first=False
    ) -> None:
        self.names = list(names)
        self.lon_first = lon_first
        self.fail = None if fail is None else np.datetime64(fail, "ns")
        self.delay = delay
        self.calls: list[list[str]] = []
        self.active = 0
        self.most_active = 0
        self._lock = threading.Lock()
        if units is not None:
            self.read_units = lambda variables: units

    def __call__(self, time_, variable) -> xr.DataArray:
        times = np.atleast_1d(np.asarray(time_, dtype="datetime64[ns]"))
        variables = [str(v) for v in np.atleast_1d(np.asarray(variable))]
        with self._lock:
            self.calls.append(variables)
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        try:
            time.sleep(self.delay)
            if self.fail is not None and (times == self.fail).any():
                raise OSError(f"cannot read {self.fail}")
            lat = SMALL_LAT[:, None] / 100.0
            lon = SMALL_LON[None, :] / 1000.0
            data = np.stack(
                [
                    np.stack(
                        [10.0 * self.names.index(v) + lat + lon for v in variables]
                    )
                    for _ in times
                ]
            ).astype(np.float32)
        finally:
            with self._lock:
                self.active -= 1
        da = xr.DataArray(
            data,
            dims=("time", "variable", "lat", "lon"),
            coords={
                "time": times,
                "variable": variables,
                "lat": SMALL_LAT,
                "lon": SMALL_LON,
            },
        )
        return da.transpose("time", "variable", "lon", "lat") if self.lon_first else da

    async def fetch(self, time_, variable) -> xr.DataArray:
        return self(time_, variable)


def _single_comm(ensemble_size: int) -> GroupComm:
    """A one-rank group carrying the whole ensemble; collectives are no-ops."""
    group = EnsembleGroup(
        block=0, group_rank=0, group_size=1, members_per_rank=ensemble_size, ranks=(0,)
    )
    return GroupComm(group, None)


def _settings(tmp_path: Path, **online) -> tuple[DictConfig, object]:
    overrides = ["scoring.mode=online", "output.retain=none"] + [
        f"scoring.online.{k}={v}" for k, v in online.items()
    ]
    cfg = compose_cfg(tmp_path, overrides)
    return cfg, parse_online_settings(cfg)


def _field(
    values: np.ndarray,
    lead: np.timedelta64,
    variables: list[str],
    members: tuple[int, ...] | None,
    time: np.datetime64 = T0,
) -> xr.DataArray:
    """A pipeline-shaped field: ``(ensemble?, time, lead_time, variable, lat, lon)``."""
    data = values[None, None] if members is None else values[:, None, None]
    dims = ("time", "lead_time", "variable", "lat", "lon")
    coords = {
        "time": np.array([time], dtype="datetime64[ns]"),
        "lead_time": np.array([lead], dtype="timedelta64[ns]"),
        "variable": np.array(variables),
        "lat": SMALL_LAT,
        "lon": SMALL_LON,
    }
    if members is not None:
        dims = ("ensemble", *dims)
        coords["ensemble"] = np.array(members, dtype=np.int64)
    return xr.DataArray(data, dims=dims, coords=coords)


def _make_scorer(
    tmp_path: Path,
    cfg: DictConfig,
    settings,
    ensemble_size: int,
    source: FixedSource,
    name: str = "stats.zarr",
    lat_weights: bool = True,
    streams: dict[str, list[str]] | None = None,
    nan_policy: str = "propagate",
    local_indices: list[int] | None = None,
) -> tuple[OnlineScorer, str]:
    comm = _single_comm(ensemble_size)
    stats = build_statistics(ensemble_size, False, settings, VARIABLES)
    region_names = None if settings.regions is None else list(settings.regions)
    groups = stats_array_groups(
        stats, VARIABLES, np.array([T0, T1]), LEADS, ensemble_size, region_names
    )
    path = str(tmp_path / "outputs" / name)
    store = open_stats_store(path, groups, region_names, resume=False, overwrite=True)
    scorer = OnlineScorer(
        settings=settings,
        comm=comm,
        verification=FieldCache(
            source,
            VARIABLES,
            GRID,
            SPATIAL,
            torch.device("cpu"),
            nan_policy=nan_policy,
            local_indices=local_indices,
        ),
        climatology=None,
        variables=VARIABLES,
        lead_times=LEADS,
        spatial_dims=("lat", "lon"),
        weights=build_spatial_weights(SPATIAL, lat_weights, regions=settings.regions),
        store=store,
        device=torch.device("cpu"),
        nan_policy=nan_policy,
        streams=streams,
    )
    return scorer, path


def _score_offsets(
    scorer: OnlineScorer,
    source: FixedSource,
    offsets: list[float],
    time: np.datetime64 = T0,
    streams: dict[str, list[str]] | None = None,
    nan_at: tuple | None = None,
) -> None:
    """Run one item whose members equal verification plus constant offsets."""
    members = tuple(range(len(offsets))) if len(offsets) > 1 else None
    item = WorkItem(
        time=time,
        final_lead_time=np.timedelta64(LEADS[-1], "s"),
        member_ids=members or (),
    )
    streams = streams or {"forecast": VARIABLES}
    scorer.begin_item(item)
    for lead in LEADS:
        valid = np.datetime64(time, "ns") + lead
        truth = source(valid, VARIABLES).values[0]
        for stream, variables in streams.items():
            index = [VARIABLES.index(v) for v in variables]
            truth_sub = truth[index]
            values = np.stack([truth_sub + o for o in offsets])
            if nan_at is not None:
                values[(slice(None), *nan_at)] = np.nan
            if members is None:
                values = values[0]
            scorer.update(item, stream, _field(values, lead, variables, members, time))
    scorer.finish_item(item)


def _finalize(cfg: DictConfig) -> xr.Dataset:
    return xr.open_zarr(finalize_stats(cfg), consolidated=True)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestSettings:
    def test_defaults(self, tmp_path) -> None:
        cfg, settings = _settings(tmp_path)
        assert online_enabled(cfg)
        assert settings.members_per_rank == 1
        assert settings.ensemble_group_size is None
        assert not settings.partition_by_variable
        assert settings.stats_store == "stats.zarr"
        assert settings.stats_write_workers == 16
        assert settings.scores_store is None
        assert settings.pairwise_comm_dtype is torch.bfloat16
        assert settings.crps_kernel == "auto"
        assert settings.moment_comm_dtype is torch.float64
        assert settings.crps and not settings.mae and not settings.lsd
        assert settings.defer_pairwise_one_step
        assert settings.variable_chunk == 4
        assert settings.nccl_timeout_s == 1800
        assert settings.regions is None

    def test_offline_mode_and_invalid_mode(self, tmp_path) -> None:
        assert not online_enabled(compose_cfg(tmp_path))
        with pytest.raises(ValueError, match="scoring.mode"):
            online_enabled(compose_cfg(tmp_path, ["scoring.mode=sideways"]))

    @pytest.mark.parametrize(
        "override,match",
        [
            ("scoring.online.members_per_rank=0", "members_per_rank"),
            ("scoring.online.stats_write_workers=0", "stats_write_workers"),
            ("scoring.online.pairwise_comm_dtype=int8", "pairwise_comm_dtype"),
            ("scoring.online.crps_kernel=fast", "crps_kernel"),
            ("scoring.online.moment_comm_dtype=bfloat16", "moment_comm_dtype"),
            ("scoring.online.variable_chunk=-1", "variable_chunk"),
            ("scoring.online.pairwise_member_tile=0", "pairwise_member_tile"),
            ("+scoring.online.pairwise_exchange=ring", "removed"),
        ],
    )
    def test_invalid_settings_are_rejected(self, tmp_path, override, match) -> None:
        cfg = compose_cfg(tmp_path, ["scoring.mode=online", override])
        with pytest.raises(ValueError, match=match):
            parse_online_settings(cfg)

    def test_regions_come_from_scoring_regions(self, tmp_path) -> None:
        cfg = compose_cfg(
            tmp_path,
            [
                "scoring.mode=online",
                "scoring.regions={global: null, north: {lat: [0, 90]}}",
            ],
        )
        settings = parse_online_settings(cfg)
        assert list(settings.regions) == ["global", "north"]

    def test_lsd_needs_a_whole_grid_region(self, tmp_path) -> None:
        cfg = compose_cfg(
            tmp_path,
            [
                "scoring.mode=online",
                "scoring.online.lsd=true",
                "scoring.regions={north: {lat: [0, 90]}}",
            ],
        )
        with pytest.raises(ValueError, match="whole-grid"):
            parse_online_settings(cfg)


# ---------------------------------------------------------------------------
# Groups and ordering
# ---------------------------------------------------------------------------


class TestGroups:
    def test_plan_groups(self, tmp_path) -> None:
        _, settings = _settings(tmp_path, members_per_rank=2)
        assert plan_groups(settings, 8) == (4, 2)
        assert plan_groups(settings, 2) == (1, 2)
        with pytest.raises(ValueError, match="divide"):
            plan_groups(settings, 3)
        _, explicit = _settings(tmp_path, members_per_rank=2, ensemble_group_size=3)
        with pytest.raises(ValueError, match="ensemble_group_size"):
            plan_groups(explicit, 8)

    def test_block_layout(self) -> None:
        group = group_for_rank(5, 8, group_size=2, members_per_rank=3)
        assert (group.block, group.group_rank, group.ranks) == (2, 1, (4, 5))
        assert group.member_ids == (3, 4, 5)
        assert group.ensemble_size == 6
        assert not group.is_root and group.root_rank == 4
        assert group_for_rank(4, 8, 2, 3).is_root
        with pytest.raises(ValueError, match="multiple"):
            group_for_rank(0, 6, 4, 1)

    def test_single_process_comm_is_a_no_op(self, tmp_path) -> None:
        _, settings = _settings(tmp_path, members_per_rank=2)
        comm = build_group_comm(settings, 0, 1, 2)
        assert not comm.active and comm.is_root
        t = torch.ones(3, dtype=torch.float64)
        assert comm.reduce(t) is t
        buffers, work = comm.all_gather(t)
        assert buffers == [t] and work is None
        assert comm.all_agree(7, torch.device("cpu"))

    def test_deterministic_campaign_is_one_group(self, tmp_path) -> None:
        _, settings = _settings(tmp_path)
        assert plan_groups(settings, 1) == (1, 1)
        assert build_group_comm(settings, 0, 1, 1).group.member_ids == (0,)


class TestOrdering:
    @staticmethod
    def _items(n_times: int, members: int, batch: int) -> list[WorkItem]:
        times = [T0 + np.timedelta64(d, "D") for d in range(n_times)]
        return work_items(
            times, np.timedelta64(12, "h"), members=members, member_batch=batch
        )

    def test_fresh_run_matches_order_for_groups(self, tmp_path) -> None:
        cfg = compose_cfg(tmp_path, ["scoring.mode=online"])
        items = self._items(5, 4, 2)
        assert order_items(cfg, items, world_size=4, group_size=2) == order_for_groups(
            items, 4, 2
        )

    def test_resume_orders_pending_items_first(self, tmp_path) -> None:
        cfg = compose_cfg(tmp_path, ["scoring.mode=online", "resume=true"])
        items = self._items(4, 4, 2)
        progress = ProgressStore(progress_path(cfg))
        done_time = items[2].time
        for item in items:
            if item.time == done_time:
                progress.mark_done(item)
        progress.close()
        ordered = order_items(cfg, items, world_size=2, group_size=2)
        assert sorted(ordered, key=lambda i: (i.time, i.member_ids)) == sorted(
            items, key=lambda i: (i.time, i.member_ids)
        )
        pending = [i for i in ordered if i.time != done_time]
        assert ordered[: len(pending)] == pending
        # What the pipeline runs keeps rank 0 and rank 1 on the same times.
        slices = [distribute_work(pending, rank, 2) for rank in (0, 1)]
        assert [i.time for i in slices[0]] == [i.time for i in slices[1]]
        assert all(i.member_ids == (0, 1) for i in slices[0])
        assert all(i.member_ids == (2, 3) for i in slices[1])

    def test_resume_reruns_a_partly_done_time_whole(self, tmp_path) -> None:
        # Time 0 fully recorded, time 1 recorded by one member group only (a
        # job stopped between the ranks' records): time 1 runs again whole.
        cfg = compose_cfg(tmp_path, ["scoring.mode=online", "resume=true"])
        items = self._items(3, 4, 2)
        progress = ProgressStore(progress_path(cfg))
        manifest = {"version": 2, "seed": 0, "streams": {"forecast": {}}}
        progress.setup(manifest)
        for item in items[:3]:
            progress.mark_done(item)
        progress.close()
        ordered = order_items(cfg, items, world_size=2, group_size=2)
        # The manifest survives the rebuild unchanged.
        assert json.loads((progress_path(cfg) / MANIFEST_NAME).read_text()) == manifest
        assert sorted(ordered, key=lambda i: (i.time, i.member_ids)) == sorted(
            items, key=lambda i: (i.time, i.member_ids)
        )
        assert [i.time for i in ordered[-2:]] == [items[0].time, items[1].time]
        assert {i.time for i in ordered[:-2]} == {items[2].time, items[4].time}
        reopened = ProgressStore(progress_path(cfg))
        assert reopened.is_done(items[0]) and reopened.is_done(items[1])
        assert not reopened.is_done(items[2])

    def test_world_size_must_fit_groups(self, tmp_path) -> None:
        cfg = compose_cfg(tmp_path, ["scoring.mode=online"])
        with pytest.raises(ValueError, match="multiple"):
            order_items(cfg, self._items(2, 4, 2), world_size=3, group_size=2)


# ---------------------------------------------------------------------------
# Accumulation against an analytic verification field
# ---------------------------------------------------------------------------


class TestAccumulation:
    """Members ``f_i = y + a_i`` with constant offsets have closed-form scores."""

    OFFSETS = [1.0, 3.0]

    @pytest.mark.parametrize("kernel", ["sorted", "pairwise"])
    def test_ensemble_scores_match_closed_forms(self, tmp_path, kernel) -> None:
        cfg, settings = _settings(
            tmp_path,
            pairwise_comm_dtype="float64",
            members_per_rank=2,
            crps_kernel=kernel,
        )
        source = FixedSource(rate_per_hour=0.5)
        scorer, _ = _make_scorer(tmp_path, cfg, settings, 2, source)
        _score_offsets(scorer, source, self.OFFSETS, T0)
        _score_offsets(scorer, source, self.OFFSETS, T1)
        scorer._store.close()

        stats = xr.open_zarr(tmp_path / "outputs" / "stats.zarr", consolidated=False)
        # Cosine weights have mean one, so their sum is the point count.
        np.testing.assert_allclose(stats["w_sum__t2m"].values, N_POINTS)
        scores = _finalize(cfg)
        a, b = self.OFFSETS
        m = (a + b) / 2
        for var in VARIABLES:
            mse = scores[f"mse__{var}"]
            assert dict(mse.sizes) == {"ensemble": 2, "time": 2, "lead_time": 3}
            np.testing.assert_allclose(mse.sel(ensemble=0).values, a**2, rtol=1e-6)
            np.testing.assert_allclose(mse.sel(ensemble=1).values, b**2, rtol=1e-6)
            np.testing.assert_allclose(
                scores[f"ensemble_mean_mse__{var}"].values, m**2, rtol=1e-6
            )
            np.testing.assert_allclose(
                scores[f"ensemble_variance__{var}"].values,
                (a - m) ** 2 + (b - m) ** 2,
                rtol=1e-6,
            )
            # Fair CRPS: mean |d_i| - |a - b| / (M (M - 1)) * (number of pairs)
            np.testing.assert_allclose(
                scores[f"crps__{var}"].values, (a + b) / 2 - abs(a - b) / 2, rtol=1e-6
            )
            # Every member exceeds the truth: all weight in rank bin 0.
            np.testing.assert_allclose(
                scores[f"rank_reliability__{var}"].values,
                (1 - 1 / 3) + 2 / 3,
                rtol=1e-6,
            )
            np.testing.assert_allclose(scores[f"bias__{var}"].values, m, rtol=1e-6)
            np.testing.assert_allclose(scores[f"corr__{var}"].values, 1.0, rtol=1e-6)
            assert f"acc__{var}" not in scores

    def test_deterministic_run_has_no_ensemble_statistics(self, tmp_path) -> None:
        cfg, settings = _settings(tmp_path)
        source = FixedSource()
        scorer, _ = _make_scorer(tmp_path, cfg, settings, 1, source)
        _score_offsets(scorer, source, [2.0], T0)
        scorer._store.close()
        scores = _finalize(cfg)
        assert "ensemble" not in scores.dims
        for var in VARIABLES:
            np.testing.assert_allclose(
                scores[f"mse__{var}"].sel(time=T0).values, 4.0, rtol=1e-6
            )
            assert np.isnan(scores[f"mse__{var}"].sel(time=T1).values).all()
            for metric in (
                "crps",
                "ensemble_variance",
                "rank_reliability",
                "ensemble_mean_mse",
            ):
                assert f"{metric}__{var}" not in scores

    def test_variables_split_over_streams_accumulate_alike(self, tmp_path) -> None:
        cfg, settings = _settings(
            tmp_path, pairwise_comm_dtype="float64", members_per_rank=2
        )
        source = FixedSource(rate_per_hour=0.25)
        one, path_one = _make_scorer(
            tmp_path, cfg, settings, 2, source, name="one.zarr"
        )
        _score_offsets(one, source, self.OFFSETS)
        one._store.close()
        two, path_two = _make_scorer(
            tmp_path, cfg, settings, 2, source, name="two.zarr"
        )
        _score_offsets(
            two, source, self.OFFSETS, streams={"forecast": ["z500"], "diag": ["t2m"]}
        )
        two._store.close()
        ds_one = xr.open_zarr(path_one, consolidated=False).sel(time=T0)
        ds_two = xr.open_zarr(path_two, consolidated=False).sel(time=T0)
        for name in ds_one.data_vars:
            np.testing.assert_allclose(
                ds_one[name].values, ds_two[name].values, rtol=1e-9
            )

    @pytest.mark.parametrize("kernel", ["sorted", "pairwise"])
    @pytest.mark.parametrize("defer", [True, False])
    def test_pairwise_deferral_and_chunking_are_transparent(
        self, tmp_path, defer, kernel
    ) -> None:
        cfg, settings = _settings(
            tmp_path,
            crps_kernel=kernel,
            pairwise_comm_dtype="float64",
            members_per_rank=3,
            defer_pairwise_one_step=str(defer).lower(),
            variable_chunk=1,
        )
        source = FixedSource()
        scorer, path = _make_scorer(tmp_path, cfg, settings, 3, source)
        offsets = [0.0, 1.0, 4.0]
        _score_offsets(scorer, source, offsets)
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        pairs = sum(abs(a - b) for i, a in enumerate(offsets) for b in offsets[i + 1 :])
        # Statistics accumulate in float32 inside the store.
        np.testing.assert_allclose(
            ds["crps_t2__t2m"].values, pairs * N_POINTS, rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["crps_t1__z500"].values, sum(offsets) * N_POINTS, rtol=1e-6
        )

    @pytest.mark.parametrize(
        "offsets, sorts",
        [([5.0, 0.0, 7.0, 1.0, 3.0, 6.0, 2.0, 4.0], True), ([4.0, 0.0, 1.0], False)],
    )
    def test_auto_kernel_sorts_from_eight_members(
        self, tmp_path, monkeypatch, offsets, sorts
    ) -> None:
        """The default kernel end to end: sorted from 8 members, all pairs below."""
        import src.online as online

        calls = []
        sorted_pair_sum = online._sorted_pair_sum

        def spy(*args, **kwargs):
            calls.append(1)
            return sorted_pair_sum(*args, **kwargs)

        monkeypatch.setattr(online, "_sorted_pair_sum", spy)
        members = len(offsets)
        cfg, settings = _settings(
            tmp_path, pairwise_comm_dtype="float64", members_per_rank=members
        )
        assert settings.crps_kernel == "auto"
        source = FixedSource()
        scorer, path = _make_scorer(tmp_path, cfg, settings, members, source)
        _score_offsets(scorer, source, offsets)
        scorer._store.close()
        assert bool(calls) is sorts
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        pairs = sum(abs(a - b) for i, a in enumerate(offsets) for b in offsets[i + 1 :])
        np.testing.assert_allclose(
            ds["crps_t2__t2m"].values, pairs * N_POINTS, rtol=1e-6
        )
        np.testing.assert_allclose(
            ds["crps_t1__z500"].values, sum(offsets) * N_POINTS, rtol=1e-6
        )

    @pytest.mark.parametrize("kernel", ["sorted", "pairwise"])
    def test_bfloat16_exchange_stays_close(self, tmp_path, kernel) -> None:
        cfg, settings = _settings(
            tmp_path,
            members_per_rank=2,
            crps_kernel=kernel,
            pairwise_comm_dtype="bfloat16",
        )
        source = FixedSource()
        scorer, path = _make_scorer(tmp_path, cfg, settings, 2, source)
        _score_offsets(scorer, source, [0.1, 0.35])
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        np.testing.assert_allclose(
            ds["crps_t2__t2m"].values, 0.25 * N_POINTS, rtol=2e-2
        )
        # The members cross the wire in bfloat16: 0.1 and 0.35 are not
        # representable, so the sum is close but not exact.
        assert not np.allclose(ds["crps_t2__t2m"].values, 0.25 * N_POINTS, rtol=1e-6)

    def test_pairwise_variables_narrow_crps(self, tmp_path) -> None:
        cfg, settings = _settings(
            tmp_path,
            members_per_rank=2,
            pairwise_comm_dtype="float64",
            pairwise_variables="[z500]",
        )
        source = FixedSource()
        scorer, path = _make_scorer(tmp_path, cfg, settings, 2, source)
        _score_offsets(scorer, source, self.OFFSETS)
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False)
        assert "crps_t2__z500" in ds and "crps_t2__t2m" not in ds
        scores = _finalize(cfg)
        assert "crps__z500" in scores and "crps__t2m" not in scores
        assert "mse__t2m" in scores

    def test_unknown_pairwise_variable_is_rejected(self, tmp_path) -> None:
        _, settings = _settings(tmp_path, pairwise_variables="[msl]")
        with pytest.raises(ValueError, match="pairwise_variables"):
            build_statistics(2, False, settings, VARIABLES)

    @pytest.mark.parametrize("kernel", ["sorted", "pairwise"])
    def test_regions_add_a_labelled_axis(self, tmp_path, kernel) -> None:
        cfg = compose_cfg(
            tmp_path,
            [
                "scoring.mode=online",
                "scoring.lat_weights=false",
                "scoring.online.members_per_rank=2",
                f"scoring.online.crps_kernel={kernel}",
                "scoring.online.pairwise_comm_dtype=float64",
                "scoring.regions={global: null, north: {lat: [0, 90]}}",
            ],
        )
        settings = parse_online_settings(cfg)
        source = FixedSource()
        scorer, path = _make_scorer(
            tmp_path, cfg, settings, 2, source, lat_weights=False
        )
        _score_offsets(scorer, source, self.OFFSETS)
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        assert ds.attrs["regions"] == ["global", "north"]
        np.testing.assert_allclose(ds["w_sum__t2m"].values[0], N_POINTS)
        np.testing.assert_allclose(ds["w_sum__t2m"].values[1], N_POINTS / 2)
        scores = _finalize(cfg)
        assert list(scores["region"].values) == ["global", "north"]
        a, b = self.OFFSETS
        np.testing.assert_allclose(
            scores["mse__t2m"].sel(time=T0, region="north", ensemble=1).values, b**2
        )
        np.testing.assert_allclose(
            scores["crps__z500"].sel(time=T0).values, (a + b) / 2 - abs(a - b) / 2
        )

    def test_masked_gridpoints_leave_constant_errors_intact(self, tmp_path) -> None:
        cfg, settings = _settings(
            tmp_path, members_per_rank=2, pairwise_comm_dtype="float64"
        )
        source = FixedSource()
        scorer, path = _make_scorer(
            tmp_path, cfg, settings, 2, source, lat_weights=False, nan_policy="mask"
        )
        # NaN in every member at one latitude row of the first variable only.
        _score_offsets(scorer, source, self.OFFSETS, nan_at=(0, 1, slice(None)))
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        np.testing.assert_allclose(ds["w_sum__t2m"].values, N_POINTS - SMALL_LON.size)
        np.testing.assert_allclose(ds["w_sum__z500"].values, N_POINTS)
        scores = _finalize(cfg)
        a, b = self.OFFSETS
        np.testing.assert_allclose(
            scores["mse__t2m"].sel(time=T0, ensemble=1).values, b**2
        )
        np.testing.assert_allclose(
            scores["crps__t2m"].sel(time=T0).values, (a + b) / 2 - abs(a - b) / 2
        )

    def test_propagate_turns_a_partly_nan_variable_nan(self, tmp_path) -> None:
        # The default policy means the same as offline: one non-finite point
        # makes every statistic of that variable at that lead NaN, and the
        # other variable keeps its scores.
        cfg, settings = _settings(
            tmp_path, members_per_rank=2, pairwise_comm_dtype="float64"
        )
        source = FixedSource()
        scorer, path = _make_scorer(
            tmp_path, cfg, settings, 2, source, lat_weights=False
        )
        _score_offsets(scorer, source, self.OFFSETS, nan_at=(0, 1, slice(None)))
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        np.testing.assert_allclose(ds["w_sum__t2m"].values, 0.0)
        np.testing.assert_allclose(ds["w_sum__z500"].values, N_POINTS)
        scores = _finalize(cfg).sel(time=T0)
        for name in ("mse", "crps", "bias", "rank_reliability"):
            assert np.isnan(scores[f"{name}__t2m"].values).all(), name
        a, b = self.OFFSETS
        np.testing.assert_allclose(scores["mse__z500"].sel(ensemble=1).values, b**2)
        np.testing.assert_allclose(
            scores["crps__z500"].values, (a + b) / 2 - abs(a - b) / 2
        )

    def test_zero_fill_counts_every_gridpoint(self, tmp_path) -> None:
        # As offline: a NaN forecast point reads 0 and stays in the
        # normalizer, so its error is the verification value itself.
        cfg, settings = _settings(
            tmp_path, members_per_rank=2, pairwise_comm_dtype="float64"
        )
        source = FixedSource()
        scorer, path = _make_scorer(
            tmp_path,
            cfg,
            settings,
            2,
            source,
            lat_weights=False,
            nan_policy="zero_fill",
        )
        _score_offsets(scorer, source, self.OFFSETS, nan_at=(0, 1, slice(None)))
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        np.testing.assert_allclose(ds["w_sum__t2m"].values, N_POINTS)
        scores = _finalize(cfg).sel(time=T0, ensemble=1)
        _, b = self.OFFSETS
        for i, lead in enumerate(LEADS):
            truth = source(np.datetime64(T0, "ns") + lead, ["t2m"]).values[0, 0]
            expected = (
                (N_POINTS - SMALL_LON.size) * b**2 + (truth[1, :] ** 2).sum()
            ) / N_POINTS
            np.testing.assert_allclose(
                scores["mse__t2m"].isel(lead_time=i).values, expected, rtol=1e-6
            )

    def test_member_less_field_for_a_batched_item_is_rejected(self, tmp_path) -> None:
        cfg, settings = _settings(tmp_path, members_per_rank=2)
        source = FixedSource()
        scorer, _ = _make_scorer(tmp_path, cfg, settings, 2, source)
        item = WorkItem(T0, np.timedelta64(12, "h"), (0, 1))
        truth = source(T0, VARIABLES).values[0]
        scorer.begin_item(item)
        with pytest.raises(ValueError, match="no 'ensemble' axis"):
            scorer.update(item, "forecast", _field(truth, LEADS[0], VARIABLES, None))

    def test_foreign_members_and_bad_layouts_are_rejected(self, tmp_path) -> None:
        cfg, settings = _settings(tmp_path, members_per_rank=2)
        source = FixedSource()
        scorer, _ = _make_scorer(tmp_path, cfg, settings, 2, source)
        item = WorkItem(T0, np.timedelta64(12, "h"), (0, 1))
        truth = source(T0, VARIABLES).values[0]
        scorer.begin_item(item)
        with pytest.raises(ValueError, match="carries members"):
            scorer.update(
                item,
                "forecast",
                _field(np.stack([truth, truth]), LEADS[0], VARIABLES, (2, 3)),
            )
        with pytest.raises(ValueError, match="lead_time"):
            scorer.update(
                item,
                "forecast",
                _field(np.stack([truth, truth]), LEADS[0], VARIABLES, (0, 1)).isel(
                    lead_time=0, drop=True
                ),
            )
        fresh, _ = _make_scorer(tmp_path, cfg, settings, 2, source, name="fresh.zarr")
        with pytest.raises(RuntimeError, match="begin_item"):
            fresh.update(
                item,
                "forecast",
                _field(np.stack([truth, truth]), LEADS[0], VARIABLES, (0, 1)),
            )

    def test_streams_outside_the_output_selection_are_ignored(self, tmp_path) -> None:
        # A diagnostic re-emitting t2m with other values must not overwrite
        # the forecast's statistics; the stream owning the variable scores it.
        cfg, settings = _settings(tmp_path)
        source = FixedSource()
        reference, path_reference = _make_scorer(
            tmp_path, cfg, settings, 1, source, name="reference.zarr"
        )
        _score_offsets(reference, source, [0.5])
        reference._store.close()
        scorer, path = _make_scorer(
            tmp_path, cfg, settings, 1, source, streams={"forecast": VARIABLES}
        )
        item = WorkItem(T0, np.timedelta64(LEADS[-1], "s"))
        scorer.begin_item(item)
        for lead in LEADS:
            valid = np.datetime64(T0, "ns") + lead
            truth = source(valid, VARIABLES).values[0]
            scorer.update(item, "diag", _field(truth + 100.0, lead, VARIABLES, None))
            scorer.update(item, "forecast", _field(truth + 0.5, lead, VARIABLES, None))
            scorer.update(item, "diag", _field(truth + 100.0, lead, VARIABLES, None))
        scorer.finish_item(item)
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False).sel(time=T0)
        ds_reference = xr.open_zarr(path_reference, consolidated=False).sel(time=T0)
        for name in ds_reference.data_vars:
            np.testing.assert_allclose(ds[name].values, ds_reference[name].values)

    def test_unscored_variables_are_ignored(self, tmp_path) -> None:
        cfg, settings = _settings(tmp_path)
        source = FixedSource()
        scorer, path = _make_scorer(tmp_path, cfg, settings, 1, source)
        item = WorkItem(T0, np.timedelta64(12, "h"))
        scorer.begin_item(item)
        extra = np.zeros((1, SMALL_LAT.size, SMALL_LON.size), dtype=np.float32)
        scorer.update(item, "diag", _field(extra, LEADS[0], ["unscored"], None))
        scorer.finish_item(item)
        scorer._store.close()
        ds = xr.open_zarr(path, consolidated=False)
        assert np.isnan(ds["w_sum__t2m"].values).all()


# ---------------------------------------------------------------------------
# Verification access and store schema
# ---------------------------------------------------------------------------


class TestVerification:
    def test_field_cache_caches_and_orders(self) -> None:
        source = FixedSource()
        cache = FieldCache(
            source, ["z500", "t2m"], GRID, SPATIAL, torch.device("cpu"), max_size=1
        )
        first = cache.get(T0)
        assert first.shape == (2, SMALL_LAT.size, SMALL_LON.size)
        np.testing.assert_allclose(first[0].numpy(), analytic_field(T0, VARIABLES)[1])
        assert cache.get(T0) is first and len(source.calls) == 1
        cache.get(T1)
        assert len(source.calls) == 2 and cache.get(T0) is not first

    def test_field_cache_crops_onto_the_scored_grid(self) -> None:
        other = OrderedDict([("lat", SMALL_LAT[:2]), ("lon", SMALL_LON)])
        cache = FieldCache(
            FixedSource(),
            VARIABLES,
            LatLonGrid(SMALL_LAT[:2], SMALL_LON),
            other,
            torch.device("cpu"),
        )
        # The library crops the source onto the smaller target grid.
        assert cache.get(T0).shape == (2, 2, SMALL_LON.size)

    def test_valid_ranges_and_zero_fill(self) -> None:
        source = FixedSource(offset=100.0)
        cache = FieldCache(
            source,
            VARIABLES,
            GRID,
            SPATIAL,
            torch.device("cpu"),
            valid_ranges={"t2m": {"max": 50.0}},
            nan_policy="zero_fill",
        )
        field = cache.get(T0)
        assert float(field[0].max()) == 50.0 and float(field[1].max()) > 50.0

    def test_coverage_check(self, tmp_path) -> None:
        class _Store:
            _da = xr.DataArray(
                np.zeros(3),
                dims=("time",),
                coords={
                    "time": np.array(
                        [T0, T0 + np.timedelta64(6, "h"), T0 + np.timedelta64(12, "h")],
                        dtype="datetime64[ns]",
                    )
                },
            )

        check_verification_coverage(_Store(), [T0], LEADS, VARIABLES)
        with pytest.raises(ValueError, match="missing"):
            check_verification_coverage(_Store(), [T0, T1], LEADS, VARIABLES)
        check_verification_coverage(
            FixedSource(), [T0, T1], LEADS, VARIABLES
        )  # unknown coverage


def _exchange_pairs(
    kernel: str,
    wire: torch.dtype,
    d_local: torch.Tensor,
    comm: GroupComm,
    weights: torch.Tensor,
    w_flat: torch.Tensor | None = None,
    defer: bool = False,
    member_tile: int = 8,
) -> torch.Tensor:
    """One :class:`PairwiseExchange` step over ``d_local`` (one variable per chunk)."""
    settings = SimpleNamespace(
        crps_kernel=kernel,
        pairwise_comm_dtype=wire,
        defer_pairwise_one_step=defer,
        variable_chunk=1,
        pairwise_member_tile=member_tile,
    )
    exchange = PairwiseExchange(settings)
    ctx = SimpleNamespace(
        d_local=d_local,
        valid=torch.ones_like(d_local, dtype=torch.bool),
        comm=comm,
        lead_index=0,
        weights=weights,
        n_spatial=2,
        w_flat=w_flat,
        n_regions=0 if w_flat is None else w_flat.shape[-1],
        ensemble_size=d_local.shape[0] * comm.group.group_size,
    )
    positions = list(range(d_local.shape[1]))
    done = exchange.step(ctx, positions, positions)
    if done is None:
        done = exchange.drain(ctx)
    return done[2]


def _all_pairs(members: torch.Tensor, weights, w_flat=None) -> torch.Tensor:
    m = members.double()
    return 0.5 * _abs_diff_weighted_sum(m, m, weights, 2, w_flat=w_flat)


class TestSortedPairSum:
    def _members(self, m: int = 7, seed: int = 0) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(m, 3, 5, 6, generator=gen)

    @pytest.mark.parametrize("member_tile", [1, 8])
    def test_matches_all_pairs(self, member_tile) -> None:
        members = self._members()
        weights = torch.rand(5, 1, generator=torch.Generator().manual_seed(1)).double()
        # Two blocks, as two ranks would gather them; member_tile 1 forces
        # several gridpoint tiles.
        out = _sorted_pair_sum(
            [members[:3], members[3:]], weights, 2, member_tile=member_tile
        )
        torch.testing.assert_close(out, _all_pairs(members, weights), rtol=1e-6, atol=0)

    def test_point_shares_sum_to_the_whole(self) -> None:
        members = self._members(m=16)
        weights = torch.ones(5, 6, dtype=torch.float64)
        whole = _sorted_pair_sum([members], weights, 2)
        shares = sum(
            _sorted_pair_sum([members], weights, 2, points=(lo, hi))
            for lo, hi in ((0, 7), (7, 7), (7, 30))
        )
        torch.testing.assert_close(shares, whole, rtol=1e-12, atol=0)

    def test_regional_weights(self) -> None:
        members = self._members()
        w_flat = torch.rand(30, 2, generator=torch.Generator().manual_seed(2))
        w_flat = w_flat.double()
        out = _sorted_pair_sum([members], torch.ones(1), 2, w_flat=w_flat)
        expected = _all_pairs(members, torch.ones(1), w_flat=w_flat)
        assert out.shape == (3, 2)
        torch.testing.assert_close(out, expected, rtol=1e-6, atol=0)

    def test_bfloat16_wire_matches_all_pairs_on_the_same_values(self) -> None:
        wire = self._members(m=12).to(torch.bfloat16)
        weights = torch.ones(5, 6, dtype=torch.float64)
        out = _sorted_pair_sum([wire], weights, 2)
        torch.testing.assert_close(out, _all_pairs(wire, weights), rtol=1e-6, atol=0)

    def test_nan_propagates_and_single_member_is_zero(self) -> None:
        members = self._members()
        members[2, 1, 0, 0] = float("nan")
        out = _sorted_pair_sum([members], torch.ones(5, 6, dtype=torch.float64), 2)
        assert torch.isnan(out[1]) and torch.isfinite(out[[0, 2]]).all()
        one = _sorted_pair_sum([members[:1]], torch.ones(5, 6, dtype=torch.float64), 2)
        assert torch.count_nonzero(one) == 0

    def test_identical_members_give_exactly_zero(self) -> None:
        members = torch.full((5, 2, 3, 4), 287.123456, dtype=torch.float32)
        out = _sorted_pair_sum([members], torch.ones(3, 4, dtype=torch.float64), 2)
        assert torch.count_nonzero(out) == 0

    def test_auto_kernel_follows_ensemble_size(self) -> None:
        assert crps_kernel_for("auto", 4) == "pairwise"
        assert crps_kernel_for("auto", 64) == "sorted"
        assert crps_kernel_for("pairwise", 64) == "pairwise"
        assert crps_kernel_for("sorted", 2) == "sorted"

    @pytest.mark.parametrize("kernel", ["sorted", "pairwise"])
    @pytest.mark.parametrize("wire", [torch.float32, torch.bfloat16])
    def test_exchange_on_one_rank(self, kernel, wire) -> None:
        members = self._members(m=6)
        weights = torch.rand(5, 1, generator=torch.Generator().manual_seed(1)).double()
        out = _exchange_pairs(kernel, wire, members, _single_comm(6), weights)
        expected = _all_pairs(members.to(wire), weights)
        torch.testing.assert_close(out, expected, rtol=1e-6, atol=0)


class TestParallelStatsWrite:
    NAMES = [f"v{i}" for i in range(40)]

    @staticmethod
    def _field(values, times, leads=(0, 1, 2)):
        names = TestParallelStatsWrite.NAMES
        return xr.DataArray(
            values,
            dims=("time", "lead_time", "variable"),
            coords={"time": times, "lead_time": list(leads), "variable": names},
        )

    def _backend(self, cls, path, **kwargs):
        times = np.array([T0, T1], dtype="datetime64[ns]")
        backend = cls(str(path), chunks={"time": 1}, **kwargs)
        backend.add_array(self._field(np.full((2, 3, len(self.NAMES)), np.nan), times))
        return backend

    @pytest.mark.parametrize("workers", [1, 16])
    def test_matches_the_serial_backend(self, tmp_path, workers) -> None:
        from earth2studio.io import ZarrBackend

        rng = np.random.default_rng(0)
        t1 = np.array([T1], dtype="datetime64[ns]")
        first = self._field(rng.normal(size=(1, 3, len(self.NAMES))), t1)
        # A label subset (orthogonal indexing), then a second write to the
        # same chunks before any flush: the later one must win, as serially.
        subset = self._field(rng.normal(size=(1, 2, len(self.NAMES))), t1, (0, 2))
        stores = []
        for cls, kwargs in (
            (ZarrBackend, {}),
            (_ParallelZarrBackend, {"workers": workers}),
        ):
            backend = self._backend(cls, tmp_path / cls.__name__, **kwargs)
            buffer = first.copy()
            backend.write(buffer)
            buffer.values[:] = 0.0  # the caller reuses its buffer
            backend.write(subset)
            stores.append(backend.to_xarray().load())
        xr.testing.assert_identical(stores[0], stores[1])

    def test_flush_waits_for_every_write_and_raises(self, tmp_path) -> None:
        backend = self._backend(_ParallelZarrBackend, tmp_path / "s", workers=4)
        store = backend._store

        def failing(name, selection, data):
            if name in ("v3", "v7"):
                raise OSError(f"disk full writing {name}")
            store(name, selection, data)

        backend._store = failing
        t1 = np.array([T1], dtype="datetime64[ns]")
        backend.write(self._field(np.ones((1, 3, len(self.NAMES))), t1))
        with pytest.raises(OSError, match="disk full writing v3"):
            backend.flush()
        assert backend._writes == []
        backend._store = store
        written = backend.to_xarray().load()
        for name in self.NAMES:
            expected = 1.0 if name not in ("v3", "v7") else np.nan
            np.testing.assert_array_equal(written[name].values[1], expected)

    def test_close_flushes_and_stops_the_pool(self, tmp_path) -> None:
        backend = self._backend(_ParallelZarrBackend, tmp_path / "s", workers=4)
        pool = backend._pool
        t1 = np.array([T1], dtype="datetime64[ns]")
        backend.write(self._field(np.ones((1, 3, len(self.NAMES))), t1))
        backend.close()
        assert backend._pool is None and pool._shutdown
        assert float(backend["v0"][1, 0]) == 1.0
        with pytest.raises(RuntimeError, match="closed"):
            backend.write(self._field(np.ones((1, 3, len(self.NAMES))), t1))

    def test_layout_follows_arrays_added_by_another_process(self, tmp_path) -> None:
        from earth2studio.io import ZarrBackend

        backend = self._backend(_ParallelZarrBackend, tmp_path / "s", workers=4)
        times = np.array([T0, T1], dtype="datetime64[ns]")
        t1 = times[1:]
        backend.write(self._field(np.ones((1, 3, len(self.NAMES))), t1))
        backend.flush()  # the layout is cached now
        extra = xr.DataArray(
            np.full((2, 3, 1), np.nan),
            dims=("time", "lead_time", "variable"),
            coords={"time": times, "lead_time": [0, 1, 2], "variable": ["extra"]},
        )
        ZarrBackend(str(tmp_path / "s"), chunks={"time": 1}).add_array(extra)
        backend.add_array(extra)  # sees it exists, does not recreate it
        backend.write(extra.isel(time=[1]).fillna(2.0))
        backend.flush()
        assert float(backend["extra"][1, 0]) == 2.0
        assert float(backend["v0"][1, 0]) == 1.0


class TestReadSplit:
    NAMES = [
        "msl",
        "q50",
        "q500",
        "t2m",
        "t50",
        "t500",
        "u10m",
        "u100m",
        "u500",
        "z500",
    ]

    def test_families(self) -> None:
        assert [
            variable_family(n) for n in ("q50", "z1000", "t2m", "u100m", "msl")
        ] == [
            "q",
            "z",
            "t2m",
            "u100m",
            "msl",
        ]

    @pytest.mark.parametrize("mode", ["variable", "family"])
    @pytest.mark.parametrize("n_ranks", [1, 2, 3, 4])
    def test_shares_cover_every_variable_once(self, mode, n_ranks) -> None:
        shares = split_read_units(self.NAMES, n_ranks, mode)
        assert len(shares) == n_ranks
        assert sorted(i for share in shares for i in share) == list(
            range(len(self.NAMES))
        )

    def test_family_keeps_levels_together(self) -> None:
        shares = split_read_units(self.NAMES, 3, "family")
        owner = {self.NAMES[i]: r for r, share in enumerate(shares) for i in share}
        for family in ("q", "t", "u", "z"):
            members = [n for n in self.NAMES if variable_family(n) == family]
            assert len({owner[n] for n in members}) == 1

    def test_read_units_hint_and_off(self) -> None:
        shares = split_read_units(self.NAMES, 3, "family", [self.NAMES])
        assert shares[0] == list(range(len(self.NAMES))) and shares[1:] == [[], []]
        assert split_read_units(self.NAMES, 2, "off")[1] == []

    def test_prefetch_matches_inline_read(self) -> None:
        source = FixedSource()
        inline = FieldCache(source, VARIABLES, GRID, SPATIAL, torch.device("cpu"))
        ahead = FieldCache(
            source, VARIABLES, GRID, SPATIAL, torch.device("cpu"), prefetch=True
        )
        ahead.prefetch(T0)
        assert torch.equal(ahead.get(T0), inline.get(T0))
        assert len(source.calls) == 2  # one read each, the prefetched one reused

    def test_deeper_read_ahead_is_bounded_ordered_and_identical(self) -> None:
        times = [T0 + np.timedelta64(6 * k, "h") for k in range(6)]
        inline = FieldCache(
            FixedSource(), VARIABLES, GRID, SPATIAL, torch.device("cpu")
        )
        source = FixedSource()
        ahead = FieldCache(
            source,
            VARIABLES,
            GRID,
            SPATIAL,
            torch.device("cpu"),
            max_size=1,
            prefetch=3,
        )
        assert ahead.prefetch_depth == 3
        for t in times:
            ahead.prefetch(t)
        # Only three reads in flight; the fourth and later are not started.
        assert sorted(ahead._pending) == [
            int(np.datetime64(t, "ns").astype("int64")) for t in times[:3]
        ]
        for k, t in enumerate(times):
            assert torch.equal(ahead.get(t), inline.get(t))
            for later in times[k + 1 : k + 4]:
                ahead.prefetch(later)
            assert len(ahead._pending) <= 3 and len(ahead._cache) == 1
        assert len(source.calls) == len(times)  # each time read exactly once
        # Reads for times the scorer has passed are dropped.
        ahead.prefetch(times[-1] + np.timedelta64(6, "h"))
        ahead.get(times[-1] + np.timedelta64(12, "h"))
        assert not ahead._pending

    def test_deep_read_ahead_refuses_sources_without_concurrent_calls(self) -> None:
        from earth2studio.data import GFS, IFS

        gfs = object.__new__(GFS)  # no network: only the type and cache flag matter
        gfs._cache = False
        ifs = object.__new__(IFS)
        cpu = torch.device("cpu")
        for source in (gfs, ifs):
            with pytest.raises(ValueError, match="verification_prefetch=2"):
                FieldCache(source, VARIABLES, GRID, SPATIAL, cpu, prefetch=2)
            # Depth 1 calls the source from one thread at a time: allowed.
            FieldCache(source, VARIABLES, GRID, SPATIAL, cpu, prefetch=1)
        gfs._cache = True  # keeps its directory between calls: allowed
        FieldCache(gfs, VARIABLES, GRID, SPATIAL, cpu, prefetch=2)
        FieldCache(FixedSource(), VARIABLES, GRID, SPATIAL, cpu, prefetch=4)

    @pytest.mark.parametrize(
        ("value", "depth"), [(True, 1), (False, 0), (None, 0), (0, 0), (3, 3)]
    )
    def test_prefetch_depth_setting(self, value, depth) -> None:
        from src.online import _prefetch_depth

        assert _prefetch_depth(value) == depth


class TestReadAhead:
    NAMES = ["u50", "u500", "t2m", "z500", "z50", "z1000", "msl"]
    TIMES = [T0 + np.timedelta64(6 * k, "h") for k in range(4)]

    def _cache(self, source, **kwargs) -> FieldCache:
        return FieldCache(
            source, self.NAMES, GRID, SPATIAL, torch.device("cpu"), **kwargs
        )

    @pytest.mark.parametrize(
        "units",
        [
            [["u50", "u500"], ["t2m"]],  # missing names
            [NAMES, ["t2m"]],  # t2m twice
            [NAMES + ["sst"]],  # unknown name
        ],
    )
    def test_read_units_must_partition_the_variables(self, units) -> None:
        with pytest.raises(ValueError, match="read_units"):
            self._cache(IndexSource(self.NAMES, units=units))

    def test_deeper_read_ahead_reads_concurrently(self) -> None:
        source = IndexSource(self.NAMES, delay=0.2)
        cache = self._cache(source, prefetch=3)
        reference = self._cache(IndexSource(self.NAMES))
        for t in self.TIMES[:3]:
            cache.prefetch(t)
        for t in self.TIMES[:3]:
            assert torch.equal(cache.get(t), reference.get(t))
        assert source.most_active > 1
        cache.close()

    def test_skipped_time_waits_for_the_read_under_way(self) -> None:
        # Depth 1 never calls the source twice at once, also when the time
        # read ahead is skipped and the next one is read inline.
        source = IndexSource(self.NAMES, delay=0.2)
        cache = self._cache(source, prefetch=1)
        reference = self._cache(IndexSource(self.NAMES))
        cache.prefetch(self.TIMES[0])
        assert torch.equal(cache.get(self.TIMES[1]), reference.get(self.TIMES[1]))
        assert source.most_active == 1
        cache.close()

    def test_miss_after_a_dropped_read_waits_for_it(self) -> None:
        # An item ends with its read under way; the next item's first get is
        # a miss.  Depth 1 still calls the source from one thread at a time.
        source = IndexSource(self.NAMES, delay=0.2)
        cache = self._cache(source, prefetch=1)
        reference = self._cache(IndexSource(self.NAMES))
        cache.prefetch(self.TIMES[0])
        cache.discard_pending()
        assert torch.equal(cache.get(self.TIMES[1]), reference.get(self.TIMES[1]))
        assert source.most_active == 1
        cache.close()

    def test_failed_read_ahead_raises_on_get(self) -> None:
        cache = self._cache(IndexSource(self.NAMES, fail=self.TIMES[1]), prefetch=1)
        cache.prefetch(self.TIMES[1])
        with pytest.raises(OSError, match="cannot read"):
            cache.get(self.TIMES[1])
        assert cache.get(self.TIMES[2]).shape[0] == len(self.NAMES)

    def test_discard_and_close_release_reads(self) -> None:
        source = IndexSource(self.NAMES, delay=0.2)
        cache = self._cache(source, prefetch=1)
        cache.prefetch(self.TIMES[0])
        cache.discard_pending()  # under way: released, not cancelled
        cache.prefetch(self.TIMES[1])  # queued behind the dropped read
        queued = cache._pending[int(np.datetime64(self.TIMES[1], "ns").astype("int64"))]
        cache.discard_pending()
        assert not cache._pending and queued.cancelled()
        cache.prefetch(self.TIMES[2])
        cache.close()
        assert cache._pool is None and not cache._pending
        cache.prefetch(self.TIMES[3])  # a no-op once closed
        assert not cache._pending
        assert cache.get(self.TIMES[3]).shape[0] == len(self.NAMES)
        cache.close()  # idempotent


class TestStoreSchema:
    def test_deterministic_schema_has_no_member_axes(self, tmp_path) -> None:
        _, settings = _settings(tmp_path)
        groups = stats_array_groups(
            build_statistics(1, False, settings, VARIABLES),
            VARIABLES,
            np.array([T0]),
            LEADS,
            1,
        )
        assert len(groups) == 1
        coords, names = groups[0]
        assert list(coords) == ["time", "lead_time"]
        assert "w_sum__t2m" in names and "sse_ensmean__z500" in names
        assert not any(n.startswith("sse_member") for n in names)

    def test_ensemble_schema_groups_by_layout(self, tmp_path) -> None:
        _, settings = _settings(tmp_path, pairwise_variables="[t2m]")
        groups = stats_array_groups(
            build_statistics(2, True, settings, VARIABLES),
            VARIABLES,
            np.array([T0]),
            LEADS,
            2,
            ["global"],
        )
        layouts = {tuple(coords): names for coords, names in groups}
        assert ("time", "region", "lead_time") in layouts
        assert ("time", "region", "ensemble", "lead_time") in layouts
        assert ("time", "region", "rank_bin", "lead_time") in layouts
        scalar = layouts[("time", "region", "lead_time")]
        assert (
            "sum_wa__t2m" in scalar
            and "crps_t1__t2m" in scalar
            and "crps_t1__z500" not in scalar
        )

    def test_reopen_skips_existing_arrays_and_checks_regions(self, tmp_path) -> None:
        _, settings = _settings(tmp_path)
        groups = stats_array_groups(
            build_statistics(1, False, settings, VARIABLES),
            VARIABLES,
            np.array([T0]),
            LEADS,
            1,
            ["global"],
        )
        path = str(tmp_path / "stats.zarr")
        store = open_stats_store(path, groups, ["global"], resume=False, overwrite=True)
        store.close()
        again = open_stats_store(path, groups, ["global"], resume=True, overwrite=False)
        assert "w_sum__t2m" in again
        again.close()
        with pytest.raises(ValueError, match="regions"):
            open_stats_store(path, groups, ["europe"], resume=True, overwrite=False)
        with pytest.raises(FileExistsError):
            open_stats_store(path, groups, ["global"], resume=False, overwrite=False)
        # A resume into a store laid out for other initial times fails at
        # setup, not at the first write after a rollout.
        longer = stats_array_groups(
            build_statistics(1, False, settings, VARIABLES),
            VARIABLES,
            np.array([T0, T1]),
            LEADS,
            1,
            ["global"],
        )
        with pytest.raises(ValueError, match="differs from the store"):
            open_stats_store(path, longer, ["global"], resume=True, overwrite=False)
        # open_stats_store refuses a resume whose store has gone missing
        # while the progress store still records finished items.
        with pytest.raises(FileNotFoundError, match="progress store records"):
            open_stats_store(
                str(tmp_path / "gone.zarr"),
                groups,
                ["global"],
                resume=True,
                overwrite=False,
                recorded=3,
            )


# ---------------------------------------------------------------------------
# Multi-reference naming
# ---------------------------------------------------------------------------


class TestMultiReference:
    def test_unset_sources_keep_plain_filenames(self, tmp_path) -> None:
        cfg = compose_cfg(tmp_path, ["scoring.mode=online"])
        assert verification_source_names(cfg) == [None]
        assert named_store_filename("stats.zarr", None) == "stats.zarr"
        assert named_store_filename("stats.zarr", "era5") == "stats__era5.zarr"
        assert named_store_filename("scores", "ifs") == "scores__ifs.zarr"

    @staticmethod
    def _with_sources(tmp_path, sources) -> DictConfig:
        cfg = compose_cfg(tmp_path, ["scoring.mode=online"])
        with open_dict(cfg):
            cfg.scoring.online.verification_sources = sources
        return cfg

    def test_named_sources_are_validated(self, tmp_path) -> None:
        cfg = self._with_sources(tmp_path, {"era5": None, "ifs-hres": None})
        assert verification_source_names(cfg) == ["era5", "ifs-hres"]
        with pytest.raises(ValueError, match="empty"):
            verification_source_names(self._with_sources(tmp_path, {}))
        with pytest.raises(ValueError, match="Invalid verification source name"):
            verification_source_names(self._with_sources(tmp_path, {"../x": None}))

    def test_fan_out_hands_every_field_to_every_reference(self, tmp_path) -> None:
        cfg, settings = _settings(
            tmp_path, members_per_rank=2, pairwise_comm_dtype="float64"
        )
        truth = FixedSource()
        shifted = FixedSource(offset=1.0)
        a, path_a = _make_scorer(
            tmp_path, cfg, settings, 2, truth, name="stats__a.zarr"
        )
        b, path_b = _make_scorer(
            tmp_path, cfg, settings, 2, shifted, name="stats__b.zarr"
        )
        _score_offsets(MultiRefScorer({"a": a, "b": b}), truth, [1.0, 3.0])
        a._store.close()
        b._store.close()
        ds_a = xr.open_zarr(path_a, consolidated=False).sel(time=T0)
        ds_b = xr.open_zarr(path_b, consolidated=False).sel(time=T0)
        np.testing.assert_allclose(ds_a["sse_member__t2m"].values[0], 1.0 * N_POINTS)
        np.testing.assert_allclose(ds_b["sse_member__t2m"].values[0], 0.0, atol=1e-9)
        np.testing.assert_allclose(ds_b["sse_member__t2m"].values[1], 4.0 * N_POINTS)
        with pytest.raises(ValueError, match="at least one"):
            MultiRefScorer({})


# ---------------------------------------------------------------------------
# End to end through the library Pipeline
# ---------------------------------------------------------------------------


def _online_cfg(
    tmp_path: Path, members_per_rank: int, extra: list[str] | None = None
) -> DictConfig:
    cfg = compose_cfg(
        tmp_path,
        [
            "scoring.mode=online",
            "output.retain=none",
            "nsteps=2",
            "ensemble_size=2",
            f"scoring.online.members_per_rank={members_per_rank}",
            "scoring.online.pairwise_comm_dtype=float64",
            f"start_times=['{T0}', '{T1}']",
            *(extra or []),
        ],
    )
    with open_dict(cfg):
        cfg.model = {
            "_target_": "earth2studio.models.px.Persistence",
            "variable": list(VARIABLES),
            "domain_coords": "latlon-small",
        }
        cfg.ic_source = {
            "_target_": "test.test_online.FixedSource",
            "offset": 0.0,
            "rate_per_hour": 0.5,
        }
        cfg.verification_source = {
            "_target_": "test.test_online.FixedSource",
            "offset": 0.0,
            "rate_per_hour": 0.5,
        }
        cfg.output.variables = list(VARIABLES)
    return cfg


def run_online(cfg: DictConfig) -> OnlineRun:
    """The online branch of ``main.run``, without the raw forecast store."""
    settings = parse_online_settings(cfg)
    runner = build_runner(cfg)
    items = build_items(cfg, runner, member_batch=settings.members_per_rank)
    schemas = runner.output_coords(max(item.final_lead_time for item in items))
    regridders = build_regridders(cfg, schemas)
    variables = stream_variables(schemas, list(cfg.output.variables))
    run = OnlineRun.build(
        cfg, settings, runner, items, schemas, regridders, variables, "cpu"
    )
    resume = bool(cfg.get("resume", False))
    tags = {**progress_tags(cfg, online=True), **run.manifest_tags}
    progress = ProgressStore(progress_path(cfg), tags=tags, overwrite=not resume)
    Pipeline(
        runner,
        output=None,
        scorer=run.scorer,
        output_variables=variables,
        regridder=regridders,
        progress=progress,
        device="cpu",
        sync=run.sync,
    ).run(run.items)
    run.finalize()
    return run


class TestEndToEnd:
    def test_persistence_ensemble_scores_its_trend(self, tmp_path) -> None:
        cfg = _online_cfg(tmp_path, members_per_rank=2)
        run = run_online(cfg)
        assert all(len(item.member_ids) == 2 for item in run.items)
        out = Path(cfg.output.path)
        assert (out / "stats.zarr").is_dir() and (out / "scores.zarr").is_dir()
        assert not (out / "forecast.zarr").exists()
        scores = xr.open_zarr(out / "scores.zarr", consolidated=True)
        assert dict(scores["mse__t2m"].sizes) == {
            "ensemble": 2,
            "time": 2,
            "lead_time": 3,
        }
        # Persistence holds the IC while the truth drifts 0.5 per hour.
        hours = LEADS.astype("timedelta64[h]").astype(float)
        for var in VARIABLES:
            mse = (
                scores[f"mse__{var}"].transpose("time", "ensemble", "lead_time").values
            )
            np.testing.assert_allclose(
                mse, np.broadcast_to((0.5 * hours) ** 2, mse.shape), atol=1e-6
            )
            np.testing.assert_allclose(
                scores[f"ensemble_variance__{var}"].values, 0.0, atol=1e-9
            )
            np.testing.assert_allclose(
                scores[f"bias__{var}"].transpose("time", "lead_time").values,
                np.broadcast_to(-0.5 * hours, (2, 3)),
                atol=1e-6,
            )
        # Deriving the scores twice gives the same store.
        finalize_online_stats(cfg)
        again = xr.open_zarr(out / "scores.zarr", consolidated=True)
        np.testing.assert_array_equal(
            again["mse__z500"].values, scores["mse__z500"].values
        )

    def test_resume_skips_finished_items_and_keeps_stats(self, tmp_path) -> None:
        cfg = _online_cfg(tmp_path, members_per_rank=2)
        run_online(cfg)
        stats_path = Path(cfg.output.path) / "stats.zarr"
        before = xr.open_zarr(stats_path, consolidated=False).load()
        with open_dict(cfg):
            cfg.resume = True
        run_online(cfg)
        after = xr.open_zarr(stats_path, consolidated=False).load()
        for name in before.data_vars:
            np.testing.assert_array_equal(before[name].values, after[name].values)

    def test_resume_checks_crps_coverage_and_moment_dtype(self, tmp_path) -> None:
        cfg = _online_cfg(tmp_path, 2, ["scoring.online.pairwise_variables=[t2m]"])
        run_online(cfg).close()
        cfg.resume = True
        cfg.scoring.online.pairwise_variables = ["z500"]
        with pytest.raises(ValueError, match="crps_pairwise"):
            run_online(cfg)
        assert not (Path(cfg.output.path) / "stats.zarr" / "crps_t1__z500").exists()
        cfg.scoring.online.pairwise_variables = ["t2m"]
        cfg.scoring.online.moment_comm_dtype = "float32"
        with pytest.raises(ValueError, match="moment_comm_dtype"):
            run_online(cfg)

    def test_deterministic_campaign(self, tmp_path) -> None:
        cfg = _online_cfg(tmp_path, members_per_rank=1, extra=["ensemble_size=1"])
        run = run_online(cfg)
        assert all(item.member_ids == () for item in run.items)
        scores = xr.open_zarr(Path(cfg.output.path) / "scores.zarr", consolidated=True)
        assert "ensemble" not in scores.dims and "crps__t2m" not in scores
        np.testing.assert_allclose(
            scores["mse__t2m"].sel(lead_time=LEADS[1]).values, 9.0, atol=1e-6
        )

    def test_named_references_write_their_own_stores(self, tmp_path) -> None:
        cfg = _online_cfg(tmp_path, members_per_rank=2)
        with open_dict(cfg):
            cfg.scoring.online.verification_sources = {
                "truth": None,
                "shifted": {
                    "_target_": "test.test_online.FixedSource",
                    "offset": 1.0,
                    "rate_per_hour": 0.5,
                },
            }
        run_online(cfg)
        out = Path(cfg.output.path)
        for name in ("truth", "shifted"):
            assert (out / f"stats__{name}.zarr").is_dir()
            assert (out / f"scores__{name}.zarr").is_dir()
        assert not (out / "stats.zarr").exists()
        truth = xr.open_zarr(out / "scores__truth.zarr", consolidated=True)
        shifted = xr.open_zarr(out / "scores__shifted.zarr", consolidated=True)
        np.testing.assert_allclose(
            truth["mse__t2m"].sel(lead_time=LEADS[0]).values, 0.0, atol=1e-9
        )
        np.testing.assert_allclose(
            shifted["mse__t2m"].sel(lead_time=LEADS[0]).values, 1.0, atol=1e-6
        )

    def test_world_size_must_be_a_multiple_of_the_group_size(self, tmp_path) -> None:
        cfg = _online_cfg(tmp_path, members_per_rank=1)  # G = 2 on one rank
        with pytest.raises(ValueError, match="multiple"):
            run_online(cfg)

    def test_scored_variable_outside_output_is_rejected(self, tmp_path) -> None:
        cfg = _online_cfg(
            tmp_path, members_per_rank=2, extra=["scoring.variables=[t2m, msl]"]
        )
        with pytest.raises(ValueError, match="scoring.variables"):
            run_online(cfg)


# ---------------------------------------------------------------------------
# Two ranks on gloo
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_two_rank_group_matches_single_process(tmp_path) -> None:
    """One member per rank over two ranks equals two members on one rank."""
    single = _online_cfg(tmp_path / "single", members_per_rank=2)
    run_online(single)
    reference = xr.open_zarr(
        Path(single.output.path) / "stats.zarr", consolidated=False
    ).load()

    out = tmp_path / "pair"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    env["PYTHONPATH"] = os.pathsep.join(
        p
        for p in (
            str(RECIPE_DIR),
            str(RECIPE_DIR.parents[1]),
            env.get("PYTHONPATH", ""),
        )
        if p
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and script
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={_free_port()}",
            __file__,
            str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    pair = xr.open_zarr(out / "outputs" / "stats.zarr", consolidated=False).load()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            pair[name].values, reference[name].values, rtol=1e-9, atol=1e-9
        )


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_two_rank_mask_agrees_across_the_group() -> None:
    """A member-local non-finite point on the non-root rank masks on both ranks."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    env["PYTHONPATH"] = os.pathsep.join(
        p
        for p in (
            str(RECIPE_DIR),
            str(RECIPE_DIR.parents[1]),
            env.get("PYTHONPATH", ""),
        )
        if p
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and script
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={_free_port()}",
            __file__,
            "--mask-check",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def _run_two_ranks(*args: str, env_extra: dict | None = None, nproc: int = 2) -> None:
    """Run this file on ``nproc`` gloo ranks with ``args`` and assert it succeeds."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    env.update(env_extra or {})
    env["PYTHONPATH"] = os.pathsep.join(
        p
        for p in (
            str(RECIPE_DIR),
            str(RECIPE_DIR.parents[1]),
            env.get("PYTHONPATH", ""),
        )
        if p
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and script
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            f"--nproc_per_node={nproc}",
            "--master_addr=127.0.0.1",
            f"--master_port={_free_port()}",
            __file__,
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_two_rank_partition_by_variable_matches_stock(tmp_path) -> None:
    """Uneven variable owners produce the same labelled stores as member owners."""
    _run_two_ranks("--variable-check", str(tmp_path))
    for shard, ref in (("variable", None), ("family", "trend"), ("family", "index")):
        for store in ("stats", "scores"):
            name = named_store_filename(f"{store}.zarr", ref)
            stock, partitioned = (
                xr.load_dataset(
                    tmp_path / shard / mode / name,
                    engine="zarr",
                    consolidated=store == "scores",
                )
                for mode in ("stock", "partitioned")
            )
            xr.testing.assert_identical(
                partitioned.coords.to_dataset(), stock.coords.to_dataset()
            )
            xr.testing.assert_allclose(partitioned, stock, rtol=1e-5, atol=1e-6)
            if store == "scores":
                assert (partitioned["ensemble_variance__z850"].values > 0).all()
            if shard == "variable":
                assert not any(key.startswith("crps") for key in partitioned)
            elif store == "stats":
                assert (partitioned["crps_t2__t2m"].values > 0).all()
            else:
                assert list(partitioned.region.values) == ["global", "north"]
                assert {k for k in partitioned if k.startswith("crps")} == {"crps__t2m"}


def _check_variable_streams(out: Path, rank: int) -> None:
    """Check zero-width receives and a missing trailing stream on one rank."""
    import torch.distributed as dist

    cfg = _online_cfg(out, 1, ["scoring.online.partition_by_variable=true"])
    streams = {"surface": ["t2m"], "upper": ["z500"], "output": ["z850"]}
    child, _ = _make_scorer(
        out,
        cfg,
        parse_online_settings(cfg),
        2,
        FixedSource(),
        streams=streams,
        local_indices=[rank],
    )
    comm = GroupComm(group_for_rank(rank, 2, 2, 1), dist.group.WORLD)
    scorer = VariableScorer({None: child}, comm, [[0], [1]])
    item = WorkItem(time=T0, final_lead_time=LEADS[-1], member_ids=(rank,))
    try:
        scorer.begin_item(item)
        for stream, names in streams.items():
            if stream == "output" and rank:
                continue
            field = analytic_field(T0, names)[None] + rank
            scorer.update(item, stream, _field(field, LEADS[0], names, (rank,)))
        scorer.finish_item(item)
        if not rank:
            state = {k: v for stat in child.statistics for k, v in stat.state().items()}
            assert torch.isfinite(state["crps_t2"][0]).all()
            assert torch.isnan(state["crps_t2"][1:]).all()
        scorer.begin_item(item)
        with pytest.raises(RuntimeError, match="different phase"):
            if rank:
                scorer.finish_item(item)
            else:
                field = analytic_field(T0, ["t2m"])[None]
                scorer.update(
                    item, "surface", _field(field, LEADS[0], ["t2m"], (rank,))
                )
    finally:
        scorer.close()
        child._store.close()


def _torchrun_variable_check(out: Path) -> int:
    """Exercise both partitions, ineligible groups and a rank-local read failure."""
    import torch.distributed as dist

    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        rank = dist.get_rank()
        _check_variable_streams(out / "streams", rank)
        names = ["z500", "t2m", "z850"]
        for shard, owners in (
            ("variable", (["z500", "t2m"], ["z850"])),
            ("family", (["z500", "z850"], ["t2m"])),
        ):
            cfg = _online_cfg(
                out / shard,
                members_per_rank=2,
                extra=["ensemble_size=4", f"scoring.online.verification_shard={shard}"],
            )
            with open_dict(cfg):
                cfg.model.variable = names
                cfg.output.variables = names
                cfg.perturbation = {
                    "_target_": "earth2studio.perturbation.Gaussian",
                    "noise_amplitude": 0.5,
                }
                if shard == "family":
                    cfg.scoring.regions = {"global": None, "north": {"lat": [0, 90]}}
                    cfg.scoring.online.pairwise_variables = ["t2m"]
                    cfg.scoring.online.verification_sources = {
                        "trend": None,
                        "index": {
                            "_target_": "test.test_online.IndexSource",
                            "names": names,
                            "units": [["z500", "z850"], ["t2m"]],
                        },
                    }
                else:
                    cfg.scoring.online.crps = False
                    cfg.scoring.online.mae = True
                    cfg.scoring.online.lsd = True
                    cfg.scoring.online.climatology = {
                        "_target_": "test.test_online.IndexSource",
                        "names": names,
                    }
            for mode in ("stock", "partitioned"):
                cfg.output.path = str(out / shard / mode)
                cfg.scoring.online.partition_by_variable = mode == "partitioned"
                run = run_online(cfg)
                run.close()
                assert isinstance(run.scorer, VariableScorer) == (mode == "partitioned")
                assert ("partition_by_variable" in run.manifest_tags) == (
                    mode == "partitioned"
                )
                if isinstance(run.scorer, VariableScorer):
                    for child in run.scorer.scorers.values():
                        assert child._verification.variables == owners[rank]
            if shard == "family":
                cfg.resume = True
                run_online(cfg).close()
                cfg.scoring.online.pairwise_variables = ["z500"]
                with pytest.raises(ValueError, match="crps_pairwise"):
                    run_online(cfg)
                cfg.scoring.online.pairwise_variables = ["t2m"]
                cfg.resume = False
                cfg.output.path = str(out / "incompatible")
                cfg.scoring.online.verification_sources.index.units = [names]
                run = run_online(cfg)
                run.close()
                assert not isinstance(run.scorer, VariableScorer)

        enabled = [
            "scoring.online.partition_by_variable=true",
            "scoring.online.nccl_timeout_s=30",
        ]
        for case, batch, extra in (
            ("single", 2, []),
            ("off", 1, ["scoring.online.verification_shard=off"]),
            ("float32", 1, ["scoring.online.moment_comm_dtype=float32"]),
            ("empty", 1, ["scoring.variables=[z500]"]),
        ):
            run = run_online(_online_cfg(out / case, batch, enabled + extra))
            run.close()
            assert isinstance(run.scorer, OnlineScorer), case
            assert "partition_by_variable" not in run.manifest_tags

        cfg = _online_cfg(out / "failure", 1, enabled)
        with open_dict(cfg):
            cfg.verification_source = {
                "_target_": "test.test_online.IndexSource",
                "names": VARIABLES,
                "fail": str(T0) if rank == 1 else None,
            }
        expected = "cannot read" if rank == 1 else "another rank"
        with pytest.raises((OSError, RuntimeError), match=expected):
            run_online(cfg)
    finally:
        dist.destroy_process_group()
    return 0


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_two_rank_share_computes_on_the_root_only() -> None:
    """The root computes once, both ranks get its field, and a failure raises."""
    _run_two_ranks("--share-check")


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_two_rank_crps_exchange_matches_all_pairs() -> None:
    """Distinct members, one variable per chunk: every rank's share reaches the root."""
    _run_two_ranks("--crps-check")


def _torchrun_crps_check() -> int:
    """Both kernels and wire dtypes on two ranks against single-process all-pairs."""
    import torch.distributed as dist

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        group = EnsembleGroup(
            block=0, group_rank=rank, group_size=2, members_per_rank=3, ranks=(0, 1)
        )
        comm = GroupComm(group, dist.group.WORLD, device="cpu")
        gen = torch.Generator().manual_seed(0)
        members = torch.randn(6, 3, 5, 7, generator=gen)  # 35 points: uneven split
        weights = torch.rand(5, 1, generator=gen).double()
        w_flat = torch.rand(35, 2, generator=gen).double()
        local = members[3 * rank : 3 * rank + 3]
        for kernel in ("sorted", "pairwise"):
            for wire in (torch.float32, torch.bfloat16):
                for regional in (None, w_flat):
                    for defer in (False, True):
                        out = _exchange_pairs(
                            kernel, wire, local, comm, weights, regional, defer, 1
                        )
                        if rank != 0:
                            continue
                        expected = _all_pairs(members.to(wire), weights, regional)
                        assert bool((expected > 0).all()), expected
                        torch.testing.assert_close(out, expected, rtol=1e-6, atol=0)
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_four_rank_verification_reads_match_an_inline_read() -> None:
    """Split reads on two groups (one rooted at rank 2) and on one group of four."""
    _run_two_ranks("--read-check", nproc=4)


def _torchrun_read_check() -> int:
    """Every split path of :class:`FieldCache` against a whole read on one rank."""
    import torch.distributed as dist

    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    cpu = torch.device("cpu")
    try:
        rank = dist.get_rank()
        pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        whole = dist.new_group([0, 1, 2, 3])
        block, member = divmod(rank, 2)
        group = EnsembleGroup(
            block=block,
            group_rank=member,
            group_size=2,
            members_per_rank=1,
            ranks=(2 * block, 2 * block + 1),
        )
        comm = GroupComm(group, pairs[block], device="cpu")
        names = TestReadAhead.NAMES
        times = TestReadAhead.TIMES[:3]

        def check(cache_names, comm_, split, prefetch=1, **source_kwargs):
            source = IndexSource(names, **source_kwargs)
            cache = FieldCache(
                source,
                cache_names,
                GRID,
                SPATIAL,
                cpu,
                comm=comm_,
                prefetch=prefetch,
                split=split,
            )
            reference = FieldCache(IndexSource(names), cache_names, GRID, SPATIAL, cpu)
            for t in times:
                cache.prefetch(t)
                field = cache.get(t)
                assert torch.equal(field, reference.get(t)), (rank, split, t)
            cache.close()
            return sorted({v for call in source.calls for v in call})

        # family: uneven shares, padding, rows reordered (u | z on the roots).
        read = check(names, comm, "family")
        assert len(read) < len(names), (rank, read)
        check(names, comm, "variable", prefetch=0)
        # One read unit: the group root reads everything and broadcasts.
        read = check(names, comm, "family", units=[names])
        assert read == (sorted(names) if member == 0 else []), (rank, read)
        # The broadcast sends (variable, lat, lon) also from a lon-first source.
        check(names, comm, "family", units=[names], lon_first=True)
        # A read failing on one rank fails both ranks of its group, no hang,
        # also when the read is not split.
        for split in ("family", "off"):
            cache = FieldCache(
                IndexSource(names, fail=times[1] if member == 1 else None),
                names,
                GRID,
                SPATIAL,
                cpu,
                comm=comm,
                prefetch=1,
                split=split,
            )
            cache.prefetch(times[0])
            cache.get(times[0])
            cache.prefetch(times[1])
            try:
                cache.get(times[1])
            except (OSError, RuntimeError) as error:
                expected = "cannot read" if member == 1 else "another rank"
                assert expected in str(error), (rank, split, error)
            else:
                raise AssertionError(f"rank {rank}: the failed read did not raise")
            cache.close()
        # read_units that depend on the rank are refused on every rank.
        units = [names] if member == 0 else [[n] for n in names]
        try:
            FieldCache(
                IndexSource(names, units=units), names, GRID, SPATIAL, cpu, comm=comm
            )
        except ValueError as error:
            assert "split the read differently" in str(error), (rank, error)
        else:
            raise AssertionError(f"rank {rank}: differing shares were accepted")
        # One group of four with three read units: rank 3 reads nothing.
        four = GroupComm(
            EnsembleGroup(
                block=0,
                group_rank=rank,
                group_size=4,
                members_per_rank=1,
                ranks=(0, 1, 2, 3),
            ),
            whole,
            device="cpu",
        )
        read = check(["z500", "z50", "t2m", "msl"], four, "family")
        assert (read == []) == (rank == 3), (rank, read)
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _da_online_cfg(tmp_path: Path, members_per_rank: int) -> DictConfig:
    """``_online_cfg`` initialized from the fake DA model's analyses."""
    cfg = _online_cfg(tmp_path, members_per_rank)
    with open_dict(cfg):
        cfg.runner = "assimilation_forecast"
        cfg.model = {
            "da": {
                "architecture": "test.test_assimilation.FakeDA",
                "load_args": {"variables": list(VARIABLES)},
                "obs_sources": {
                    "conv": {"_target_": "test.test_assimilation.FakeObsSource"},
                    "sat": {
                        "_target_": "test.test_assimilation.FakeObsSource",
                        "enabled": False,
                    },
                },
            },
            "forecast": {
                "_target_": "earth2studio.models.px.Persistence",
                "variable": list(VARIABLES),
                "domain_coords": "latlon-small",
            },
            "fill_missing_variables": False,
        }
    return cfg


@pytest.mark.skipif(
    os.environ.get("E2S_EVAL_SKIP_MULTIRANK") == "1", reason="multi-rank test disabled"
)
def test_two_rank_group_runs_each_analysis_once(tmp_path) -> None:
    """Only the group root runs the DA model, and the scores match one rank."""
    single = _da_online_cfg(tmp_path / "single", members_per_rank=2)
    run_online(single)
    reference = xr.open_zarr(
        Path(single.output.path) / "stats.zarr", consolidated=False
    ).load()
    out = tmp_path / "pair"
    _run_two_ranks(
        "--da-share",
        str(out),
        env_extra={"EARTH2STUDIO_DATA_CACHE": str(tmp_path / "cache")},
    )
    pair = xr.open_zarr(out / "outputs" / "stats.zarr", consolidated=False).load()
    for name in reference.data_vars:
        np.testing.assert_allclose(
            pair[name].values, reference[name].values, rtol=1e-9, atol=1e-9
        )
    # One analysis per initial condition, each on the root.
    counts = [int((out / f"analyses_rank{r}.txt").read_text()) for r in (0, 1)]
    assert counts == [2, 0]


def _torchrun_share_check() -> int:
    """Rank 0, the root of a two-rank group, computes; both ranks get the field."""
    import torch.distributed as dist

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        group = EnsembleGroup(
            block=0, group_rank=rank, group_size=2, members_per_rank=1, ranks=(0, 1)
        )
        comm = GroupComm(group, dist.group.WORLD, device="cpu")
        values = np.arange(2 * N_POINTS, dtype=np.float32).reshape(
            1, 2, SMALL_LAT.size, SMALL_LON.size
        )
        calls = []

        def compute() -> xr.DataArray:
            calls.append(rank)
            return xr.DataArray(
                values,
                dims=("time", "variable", "lat", "lon"),
                coords={
                    "time": np.array([T0], dtype="datetime64[ns]"),
                    "variable": np.array(VARIABLES),
                    "lat": SMALL_LAT,
                    "lon": SMALL_LON,
                },
                attrs={"source": "root"},
            )

        field = comm.share(compute)
        assert calls == ([0] if rank == 0 else []), (rank, calls)
        np.testing.assert_array_equal(field.values, values)
        assert field.dims == ("time", "variable", "lat", "lon"), field.dims
        assert field.attrs == {"source": "root"}, field.attrs
        assert list(field.coords["variable"].values) == VARIABLES

        def fail() -> xr.DataArray:
            raise ValueError("no observations")

        try:
            comm.share(fail)
        except (ValueError, RuntimeError) as error:
            assert "no observations" in str(error), error
        else:
            raise AssertionError(f"rank {rank}: share did not raise")
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _torchrun_da_share(out: Path) -> int:
    """One rank of a two-rank online run initialized from fake DA analyses."""
    import torch.distributed as dist

    import test.test_assimilation as fake

    analyses = []
    call = fake.FakeDA.__call__

    def counted(self, *args, **kwargs):
        analyses.append(1)
        return call(self, *args, **kwargs)

    fake.FakeDA.__call__ = counted
    dist.init_process_group("gloo")
    try:
        run_online(_da_online_cfg(out, members_per_rank=1))
        (out / f"analyses_rank{dist.get_rank()}.txt").write_text(str(len(analyses)))
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _torchrun_mask_check() -> int:
    """Both ranks of a two-rank group derive one mask from rank 1's NaN."""
    import torch.distributed as dist
    from src.online import _valid_mask

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        group = EnsembleGroup(
            block=0, group_rank=rank, group_size=2, members_per_rank=1, ranks=(0, 1)
        )
        comm = GroupComm(group, dist.group.WORLD)
        finite = torch.ones((2, 4, 8), dtype=torch.bool)
        if rank == 1:
            finite[0, 1, 3] = False
        masked = _valid_mask(finite, "mask", comm)
        assert not bool(masked[0, 1, 3]) and int(masked.sum()) == 2 * 4 * 8 - 1, rank
        whole = _valid_mask(finite, "propagate", comm)
        assert not bool(whole[0].any()) and bool(whole[1].all()), rank
        assert bool(_valid_mask(finite, "zero_fill", comm).all()), rank
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _torchrun_main() -> int:
    """One rank of the two-rank run: ``torchrun ... test_online.py OUT``."""
    import torch.distributed as dist

    from earth2studio.grids import list_grids, register_grid

    if sys.argv[1] == "--mask-check":
        return _torchrun_mask_check()
    if sys.argv[1] == "--share-check":
        return _torchrun_share_check()
    if sys.argv[1] == "--crps-check":
        return _torchrun_crps_check()

    if sys.argv[1] == "--read-check":
        return _torchrun_read_check()
    if "latlon-small" not in list_grids():
        register_grid("latlon-small", GRID)
    if sys.argv[1] == "--variable-check":
        return _torchrun_variable_check(Path(sys.argv[2]))
    if sys.argv[1] == "--da-share":
        return _torchrun_da_share(Path(sys.argv[2]))
    out = Path(sys.argv[1])
    dist.init_process_group("gloo")
    try:
        run_online(_online_cfg(out, members_per_rank=1))
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(_torchrun_main())
