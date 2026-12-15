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

"""Components initialized before or after the item time (``init_offsets``).

The operational setting: a regional model initialized at the item time is
driven by a global model initialized from the analysis six hours earlier, the
latest run available. Clock models make the times each side sees checkable.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import xarray as xr
from test_coupling_toys import (
    ATMOS_GRID,
    OCEAN_GRID,
    T0,
    TO_ATMOS,
    TO_OCEAN,
    Fill,
    H,
    _check,
    atmosphere,
    ocean,
    run,
    series,
    signature,
)

from earth2studio.coupling import Connector, CoupledRunner, CouplingError
from earth2studio.data import InitOffsetSource
from earth2studio.io import KVBackend
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.run import Pipeline, WorkItem, work_items
from earth2studio.utils import coord_array_like
from earth2studio.utils.type import CoordinateSystem


def _hours(time: np.ndarray) -> np.ndarray:
    return (np.asarray(time, "datetime64[ns]") - T0) / H


def _field(values: np.ndarray, coords: dict) -> xr.DataArray:
    shape = values.shape + (len(ATMOS_GRID.latitude), len(ATMOS_GRID.longitude))
    data = np.broadcast_to(values[..., None, None], shape).astype(np.float32)
    dims = (*coords, "lat", "lon")
    coords = coords | {"lat": ATMOS_GRID.latitude, "lon": ATMOS_GRID.longitude}
    return xr.DataArray(data.copy(), dims=dims, coords=coords)


class Analysis:
    """Analysis source whose value is its valid time in hours from ``T0``."""

    def __init__(self) -> None:
        self.times: list[np.datetime64] = []

    def __call__(self, time: np.ndarray, variable: np.ndarray) -> xr.DataArray:
        time, variable = np.atleast_1d(time), np.atleast_1d(variable)
        self.times.extend(time)
        values = np.repeat(_hours(time)[:, None], len(variable), axis=1)
        return _field(values, {"time": time, "variable": variable})


class Forecast:
    """Forecast source with value ``1000 * cycle + valid`` in hours from ``T0``."""

    def __init__(self) -> None:
        self.requests: list[tuple[np.datetime64, np.timedelta64]] = []

    def __call__(
        self, time: np.ndarray, lead_time: np.ndarray, variable: np.ndarray
    ) -> xr.DataArray:
        time, lead_time = np.atleast_1d(time), np.atleast_1d(lead_time)
        variable = np.atleast_1d(variable)
        self.requests.extend((t, lead) for t in time for lead in lead_time)
        cycle = _hours(time)[:, None]
        valid = cycle + lead_time / H
        values = np.repeat((1000 * cycle + valid)[..., None], len(variable), axis=2)
        coords = {"time": time, "lead_time": lead_time, "variable": variable}
        return _field(values, coords)


class Clock(PrognosticMixin):
    """Model ``g <- g + step + 0 * forcing``, recording the times it is called at.

    Started from :class:`Analysis`, ``g`` is the forecast's valid time in hours.
    """

    def __init__(self, step: int = 1, forcing: bool = False) -> None:
        self.hours = step
        self.forcing = forcing
        self.calls: list[tuple[np.datetime64, list[int]]] = []
        self.forced: list[float] = []

    def input_coords(self) -> CoordinateSystem:
        return signature(["g"], ATMOS_GRID)

    def forcing_coords(self) -> tuple[CoordinateSystem, ...]:
        return (signature(["f"], ATMOS_GRID, [self.hours]),) if self.forcing else ()

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        leads = input_coords["lead_time"].values[-1:] + self.hours * H
        return input_coords.assign_coords(lead_time=leads)

    def _advance(self, x: xr.DataArray, *forcing: xr.DataArray) -> xr.DataArray:
        _check(x, self.input_coords())
        self.calls.append(
            (x["time"].values[0], [int(v) for v in x["lead_time"].values / H])
        )
        self.forced.extend(float(f.mean()) for f in forcing)
        y = x.isel(lead_time=[-1]) + self.hours
        return y.assign_coords(lead_time=y["lead_time"] + self.hours * H)

    def initialize(self, x, *forcing):  # type: ignore[no-untyped-def,override]
        return self._advance(x, *forcing), None

    def step(self, y, *forcing, state=None):  # type: ignore[no-untyped-def,override]
        return self._advance(y, *forcing), None

    def to(self, device: torch.device) -> Clock:
        return self


class Regional(PrognosticMixin):
    """Hourly model copying its conditioning ``g`` at the next hour into ``r``."""

    def __init__(self) -> None:
        self.forcing: list[tuple[np.datetime64, int, float]] = []

    def input_coords(self) -> CoordinateSystem:
        return signature(["r"], ATMOS_GRID)

    def forcing_coords(self) -> CoordinateSystem:
        return signature(["g"], ATMOS_GRID, [1])

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        leads = input_coords["lead_time"].values[-1:] + H
        return input_coords.assign_coords(lead_time=leads)

    def _advance(self, x: xr.DataArray, g: xr.DataArray) -> xr.DataArray:
        self.forcing.append(
            (g["time"].values[0], int(g["lead_time"].values[0] / H), float(g.mean()))
        )
        y = x.isel(lead_time=[-1]) * 0 + float(g.mean())
        return y.assign_coords(lead_time=y["lead_time"] + H)

    def initialize(self, x, g):  # type: ignore[no-untyped-def,override]
        return self._advance(x, g), None

    def step(self, y, g, state=None):  # type: ignore[no-untyped-def,override]
        return self._advance(y, g), None

    def to(self, device: torch.device) -> Regional:
        return self


def _operational(step: int = 1, offset: int = -6) -> tuple[CoupledRunner, dict]:
    parts = {
        "global": Clock(step),
        "regional": Regional(),
        "global_ic": Analysis(),
        "regional_ic": Analysis(),
    }
    runner = CoupledRunner(
        {"global": parts["global"], "regional": parts["regional"]},
        [Connector("global", "regional", time="exact" if step == 1 else "hold")],
        sources={"global": parts["global_ic"], "regional": parts["regional_ic"]},
        init_offsets={"global": np.timedelta64(offset, "h")},
    )
    return runner, parts


def _streams(runner: CoupledRunner, hours: int) -> dict[str, dict[int, float]]:
    streams: dict[str, dict[int, float]] = {}
    for step in runner.run_item(WorkItem(T0, np.timedelta64(hours, "h"))):
        for name, x in step.items():
            for i, lead in enumerate(x["lead_time"].values):
                value = float(x.isel(lead_time=i).mean())
                streams.setdefault(name, {})[int(lead / H)] = value
    return streams


def test_earlier_component_runs_from_the_earlier_analysis() -> None:
    runner, parts = _operational()
    streams = _streams(runner, 3)

    # The global model starts from the analysis six hours before the item time,
    # on its own clock, and steps through the six hours before it.
    assert parts["global_ic"].times == [T0 - 6 * H]
    assert parts["regional_ic"].times == [T0]
    calls = parts["global"].calls
    assert all(time == T0 - 6 * H for time, _ in calls)
    assert [leads for _, leads in calls] == [[h] for h in range(9)]

    # Its frames are published at their valid times; those before the item time
    # are left out of its stream, so the stream starts with the 6 h forecast.
    assert streams["global"] == {h: float(h) for h in range(4)}

    # The regional model is conditioned at the same valid times, by the global
    # model's 7 h to 9 h forecasts, labelled on its own clock.
    assert parts["regional"].forcing == [(T0, 1, 1.0), (T0, 2, 2.0), (T0, 3, 3.0)]
    assert streams["regional"] == {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}


def test_earlier_schedule_signatures_and_requests() -> None:
    runner, parts = _operational()
    final = np.timedelta64(3, "h")
    coords = runner.output_coords(final)
    leads = coords["global"]["lead_time"].values / H
    np.testing.assert_array_equal(leads, [0, 1, 2, 3])
    plan = runner.describe(final)
    assert "every 1h, initialized at -6h" in plan
    assert "-6h" in plan and "regional" in plan

    requests = runner.data_requests(WorkItem(T0, final))
    analysis = [r for r in requests if r.source is parts["global_ic"]]
    assert len(analysis) == 1
    # Analysis sources are read at valid times: the item time plus the lead.
    assert analysis[0].time[0] == T0
    assert analysis[0].lead_time[0] == -6 * H


def test_earlier_six_hourly_component_drives_an_hourly_one() -> None:
    # A 6 h global model started 6 h earlier publishes its first chunk at the item
    # time, during initialization. Hold takes frames published on an earlier
    # tick, so each 6 h frame conditions the following six hours.
    runner, parts = _operational(step=6)
    streams = _streams(runner, 12)
    assert streams["global"] == {0: 0.0, 6: 6.0, 12: 12.0}
    forcing = [value for _, _, value in parts["regional"].forcing]
    assert forcing == [0.0] * 6 + [6.0] * 6


def test_earlier_forecast_sources_read_the_earlier_cycle() -> None:
    forcing = Forecast()
    model = Clock(step=6, forcing=True)
    runner = CoupledRunner(
        {"global": model},
        sources={"global": (Analysis(), forcing)},
        init_offsets={"global": np.timedelta64(-6, "h")},
    )
    final = np.timedelta64(6, "h")
    streams = _streams(runner, 6)
    assert streams["global"] == {0: 0.0, 6: 6.0}
    # Forcing for the 00 h and 06 h steps comes from cycle -6 h at 6 h and 12 h.
    assert forcing.requests == [(T0 - 6 * H, 6 * H), (T0 - 6 * H, 12 * H)]
    assert model.forced == [1000 * -6 + 0.0, 1000 * -6 + 6.0]

    # Requests name one offset wrapper per slot, labelled on the item's clock.
    requests = runner.data_requests(WorkItem(T0, final))
    shifted = [r for r in requests if isinstance(r.source, InitOffsetSource)]
    assert [r.lead_time[0] / H for r in shifted] == [0, 6]
    assert shifted[0].source is shifted[1].source
    assert shifted[0].source.source is forcing


def test_earlier_component_under_pipeline() -> None:
    runner, _ = _operational()
    stores = {"global": KVBackend(), "regional": KVBackend()}
    times = [T0, T0 + np.timedelta64(12, "h")]
    Pipeline(runner, output=stores, device="cpu").run(
        work_items(times, np.timedelta64(3, "h"))
    )
    g = stores["global"]["g"].numpy()[..., 0, 0]
    np.testing.assert_array_equal(g, [[0, 1, 2, 3], [12, 13, 14, 15]])
    r = stores["regional"]["r"].numpy()[..., 0, 0]
    np.testing.assert_array_equal(r, [[0, 1, 2, 3], [12, 13, 14, 15]])


class Copy:
    """Diagnostic copying ``g``, recording the valid times it is called at."""

    def __init__(self) -> None:
        self.valid: list[int] = []

    def input_coords(self) -> CoordinateSystem:
        return signature(["g"], ATMOS_GRID)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        return input_coords.assign_coords(variable=["c"])

    def to(self, device: torch.device) -> Copy:
        return self

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        self.valid.append(int(x["lead_time"].values[0] / H))
        return x.assign_coords(variable=["c"])


def test_diagnostic_of_earlier_component_streams_from_the_item_time() -> None:
    copy = Copy()
    runner = CoupledRunner(
        {"global": Clock(), "copy": copy},
        [Connector("global", "copy")],
        sources={"global": Analysis()},
        init_offsets={"global": np.timedelta64(-6, "h")},
    )
    streams = _streams(runner, 2)
    # It may run on the earlier frames, but streams start at the item time.
    assert copy.valid == list(range(-6, 3))
    assert streams["copy"] == {0: 0.0, 1: 1.0, 2: 2.0}
    leads = runner.output_coords(np.timedelta64(2, "h"))["copy"]["lead_time"]
    np.testing.assert_array_equal(leads.values / H, [0, 1, 2])


def test_later_component_conditioned_by_a_coupled_producer() -> None:
    # A regional model starting 2 h after the item time, from the analysis then,
    # conditioned by a global model started at the item time.
    regional_ic = Analysis()
    regional = Regional()
    runner = CoupledRunner(
        {"global": Clock(), "regional": regional},
        [Connector("global", "regional")],
        sources={"global": Analysis(), "regional": regional_ic},
        init_offsets={"regional": np.timedelta64(2, "h")},
    )
    final = np.timedelta64(5, "h")
    assert "every 1h, initialized at +2h" in runner.describe(final)
    streams = _streams(runner, 5)
    assert regional_ic.times == [T0 + 2 * H]
    # On its own clock: started at T0 + 2 h, conditioned at +1 h to +3 h by the
    # global frames valid at +3 h to +5 h.
    assert regional.forcing == [(T0 + 2 * H, h, 2.0 + h) for h in (1, 2, 3)]
    assert streams["regional"] == {h: float(h) for h in range(2, 6)}
    assert streams["global"] == {h: float(h) for h in range(6)}
    leads = runner.output_coords(final)["regional"]["lead_time"].values / H
    np.testing.assert_array_equal(leads, [2, 3, 4, 5])


def test_offsetting_every_component_changes_nothing() -> None:
    # The held atmosphere/ocean feedback pair, both started 6 h earlier, has no
    # SST source: before the item time, the atmosphere must hold-read the
    # ocean's initial condition as the unshifted run does at +0 h.
    def build(offsets: dict | None) -> CoupledRunner:
        return CoupledRunner(
            {"atmos": atmosphere(), "ocean": ocean()},
            [
                Connector("ocean", "atmos", time="hold", regridder=TO_ATMOS),
                Connector("atmos", "ocean", regridder=TO_OCEAN),
            ],
            sources={
                "atmos": Fill(ATMOS_GRID, {"z1000": 0.0, "sst": 2.0}),
                "ocean": Fill(OCEAN_GRID, {"sst": 2.0, "z1000": 0.0}),
            },
            init_offsets=offsets,
        )

    offset = np.timedelta64(-6, "h")
    plain = run(build(None), 102)
    shifted = run(build({"atmos": offset, "ocean": offset}), 96)
    for name in ("atmos", "ocean"):
        expected = {h - 6: v for h, v in series(plain[name]).items() if h >= 6}
        np.testing.assert_allclose(
            list(series(shifted[name]).values()),
            [expected[h] for h in series(shifted[name])],
            rtol=1e-6,
        )
        assert set(series(shifted[name])) <= set(expected)


class History(Clock):
    """Clock with a two-frame input history, -6 h and 0 h, like FengWu."""

    def input_coords(self) -> CoordinateSystem:
        return signature(["g"], ATMOS_GRID, [-6, 0])

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        leads = input_coords["lead_time"].values[-1:] + self.hours * H
        return coord_array_like(input_coords, {"lead_time": leads})


@pytest.mark.parametrize("model", [Clock, History])
def test_component_starting_after_the_end_does_nothing(model) -> None:
    late_ic = Analysis()
    runner = CoupledRunner(
        {"base": Clock(), "late": model()},
        sources={"base": Analysis(), "late": late_ic},
        init_offsets={"late": np.timedelta64(6, "h")},
    )
    # Ending at +3 h, the late component fetches, runs and streams nothing.
    final = np.timedelta64(3, "h")
    assert "late" not in _streams(runner, 3)
    assert runner.output_coords(final)["late"].sizes["lead_time"] == 0
    requests = runner.data_requests(WorkItem(T0, final))
    assert all(r.source is not late_ic for r in requests)
    assert late_ic.times == []
    # Ending at +8 h, it starts at +6 h and stops at the end.
    assert _streams(runner, 8)["late"] == {6: 6.0, 7: 7.0, 8: 8.0}
    history = [T0 + 6 * H] if model is Clock else [T0, T0 + 6 * H]
    assert late_ic.times == history


def test_component_starting_after_the_end_under_pipeline() -> None:
    runner = CoupledRunner(
        {"base": Clock(), "late": Clock()},
        sources={"base": Analysis(), "late": Analysis()},
        init_offsets={"late": np.timedelta64(6, "h")},
    )
    # The same stores serve items that end before and after the late start.
    for hours, late in ((3, None), (8, [6, 7, 8])):
        stores = {"base": KVBackend(), "late": KVBackend()}
        Pipeline(runner, output=stores, device="cpu").run(
            work_items([T0], np.timedelta64(hours, "h"))
        )
        base = stores["base"]["g"].numpy()[0, :, 0, 0]
        np.testing.assert_array_equal(base, np.arange(hours + 1))
        if late is None:
            assert "g" not in stores["late"].root
        else:
            np.testing.assert_array_equal(stores["late"]["g"].numpy()[0, :, 0, 0], late)


@pytest.mark.parametrize(
    "offset, leads",
    [
        (np.timedelta64(-1, "h"), np.arange(4) * np.timedelta64(3600, "s")),
        (
            np.timedelta64(-500, "ms"),
            np.array([3599500, 7199500, 10799500], dtype="timedelta64[ms]"),
        ),
    ],
)
def test_offset_finer_than_the_model_lead_times(offset, leads) -> None:
    runner = CoupledRunner(
        {"base": Clock(), "shifted": Clock()},
        sources={"base": Analysis(), "shifted": Analysis()},
        init_offsets={"shifted": offset},
    )
    final = np.timedelta64(3, "h")
    coords = runner.output_coords(final)["shifted"]["lead_time"]
    # The model's own precision is kept unless the offset needs a finer one.
    expected_dtype = leads.dtype if offset == np.timedelta64(-1, "h") else "m8[ns]"
    assert coords.dtype == np.dtype(expected_dtype)
    np.testing.assert_array_equal(coords.values, leads)
    stores = {"base": KVBackend(), "shifted": KVBackend()}
    Pipeline(runner, output=stores, device="cpu").run(work_items([T0], final))
    assert stores["shifted"]["g"].shape[1] == len(leads)


@pytest.mark.parametrize("order", [("global", "regional"), ("regional", "global")])
def test_exact_reads_before_the_item_time_wait_for_the_producer(order) -> None:
    # Both start 2 h early. The regional model's -1 h and 0 h conditioning are
    # global forecasts, not source data, whichever component is declared first.
    regional_forcing = Analysis()
    regional = Regional()
    models = {"global": Clock(), "regional": regional}
    offset = np.timedelta64(-2, "h")
    runner = CoupledRunner(
        {name: models[name] for name in order},
        [Connector("global", "regional")],
        sources={"global": Analysis(), "regional": (Analysis(), regional_forcing)},
        init_offsets={"global": offset, "regional": offset},
    )
    _streams(runner, 2)
    assert [value for *_, value in regional.forcing] == [-1.0, 0.0, 1.0, 2.0]
    assert regional_forcing.times == []


def test_frames_before_a_later_producer_starts_come_from_the_source() -> None:
    # The global model starts at +2 h: the regional model's +1 h conditioning
    # comes from its source (the analysis), +2 h from the global initial
    # condition, and later hours from the global forecast.
    regional_forcing = Analysis()
    regional = Regional()
    runner = CoupledRunner(
        {"regional": regional, "global": Clock()},
        [Connector("global", "regional")],
        sources={"global": Analysis(), "regional": (Analysis(), regional_forcing)},
        init_offsets={"global": np.timedelta64(2, "h")},
    )
    _streams(runner, 4)
    assert [value for *_, value in regional.forcing] == [1.0, 2.0, 3.0, 4.0]
    assert regional_forcing.times == [T0 + H]


class Pair:
    """Diagnostic recording (valid hour, exact input ``a``, held input ``b``)."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, float, float]] = []

    def input_coords(self) -> tuple[CoordinateSystem, CoordinateSystem]:
        return signature(["a"], ATMOS_GRID), signature(["b"], ATMOS_GRID)

    def output_coords(
        self, a: CoordinateSystem, b: CoordinateSystem
    ) -> CoordinateSystem:
        return a.assign_coords(variable=["s"])

    def to(self, device: torch.device) -> Pair:
        return self

    def __call__(self, a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
        valid = int(a["lead_time"].values[0] / H)
        self.calls.append((valid, float(a.mean()), float(b.mean())))
        return a.copy(data=a.data + b.data).assign_coords(variable=["s"])


def test_later_initial_condition_waits_for_its_valid_time() -> None:
    # The late component's +6 h initial condition is published on the +6 h
    # tick, so the diagnostic holds the hourly component's +5 h frame, not its
    # +0 h frame, when it runs for +6 h.
    pair = Pair()
    runner = CoupledRunner(
        {"base": Clock(), "late": Clock(), "pair": pair},
        [
            Connector("late", "pair", slot=0, variables={"a": "g"}),
            Connector("base", "pair", slot=1, variables={"b": "g"}, time="hold"),
        ],
        sources={"base": Analysis(), "late": Analysis()},
        init_offsets={"late": np.timedelta64(6, "h")},
    )
    _streams(runner, 7)
    assert pair.calls == [(6, 6.0, 5.0), (7, 7.0, 6.0)]
    plan = runner.describe(np.timedelta64(7, "h"))
    assert "+6h  late  initial condition  -> +6h" in plan


def test_run_can_end_at_a_later_initial_condition() -> None:
    runner = CoupledRunner(
        {"late": Clock()},
        sources={"late": Analysis()},
        init_offsets={"late": np.timedelta64(6, "h")},
    )
    assert _streams(runner, 6) == {"late": {6: 6.0}}
    leads = runner.output_coords(np.timedelta64(6, "h"))["late"]["lead_time"]
    np.testing.assert_array_equal(leads.values / H, [6])
    with pytest.raises(ValueError, match="not a lead time"):
        runner.output_coords(np.timedelta64(5, "h"))


def test_zero_offset_matches_no_offset() -> None:
    shifted, _ = _operational(offset=0)
    plain = CoupledRunner(
        {"global": Clock(), "regional": Regional()},
        [Connector("global", "regional")],
        sources={"global": Analysis(), "regional": Analysis()},
    )
    assert _streams(shifted, 3) == _streams(plain, 3)
    assert shifted.describe(np.timedelta64(3, "h")) == plain.describe(
        np.timedelta64(3, "h")
    )


def test_init_offset_errors() -> None:
    def build(offsets: dict, components: dict | None = None) -> CoupledRunner:
        return CoupledRunner(
            components or {"global": Clock()},
            sources={"global": Analysis()},
            init_offsets=offsets,
        )

    with pytest.raises(CouplingError, match="unknown component 'globl'"):
        build({"globl": np.timedelta64(-6, "h")})
    with pytest.raises(CouplingError, match="offset for 'global' is NaT"):
        build({"global": np.timedelta64("NaT", "h")})

    class Diagnostic:
        def input_coords(self) -> CoordinateSystem:
            return signature(["g"], ATMOS_GRID)

        def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
            return input_coords

        def __call__(self, x: xr.DataArray) -> xr.DataArray:
            return x

    with pytest.raises(CouplingError, match="diagnostic 'copy'"):
        CoupledRunner(
            {"global": Clock(), "copy": Diagnostic()},
            [Connector("global", "copy")],
            sources={"global": Analysis()},
            init_offsets={"copy": np.timedelta64(-6, "h")},
        )
