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

"""CoupledRunner scheduling, execution and validation on tiny CPU components."""

import zlib
from collections.abc import Mapping

import numpy as np
import pytest
import torch
import xarray as xr
from loguru import logger
from test_coupling_toys import (
    ATMOS_GRID,
    OCEAN_GRID,
    T0,
    TO_ATMOS,
    TO_OCEAN,
    Bucket,
    Double,
    Fill,
    H,
    Observations,
    Rain,
    _Toy,
    atmosphere,
    ocean,
    run,
    series,
    signature,
    toy_runner,
)

from earth2studio.coupling import Connector, CoupledRunner, CouplingError
from earth2studio.grids import NearestRegridder
from earth2studio.models.batch import batch_func
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.perturbation import BredVector, Gaussian
from earth2studio.run import PrognosticRunner, Runner, WorkItem
from earth2studio.utils import coord_array, coord_array_like
from earth2studio.utils.type import CoordinateSystem

# -- the #1229 toy -------------------------------------------------------------


def test_reproduces_the_hand_computed_toy(ic_sources: Mapping[str, Fill]) -> None:
    runner: Runner = toy_runner(ic_sources)
    streams = run(runner, 96)  # type: ignore[arg-type]
    z, sst = series(streams["atmos"]), series(streams["ocean"])
    assert list(z) == list(range(0, 97, 6))
    assert list(sst) == [0, 48, 96]
    np.testing.assert_allclose(z[48], 9.6, atol=1e-5)
    # The ocean's 48 h mean covers (T - 48h, T]: at +48h, z over +6h..+48h
    # averages 1.2 * 4.5, so sst = 2 + 0.01 * 5.4; z then rises 1 + 0.1 * 2.054
    # per step until +96h.
    np.testing.assert_allclose(z[96], 19.2432, atol=1e-4)
    np.testing.assert_allclose(sst[48], 2.054, atol=1e-6)
    np.testing.assert_allclose(sst[96], 2.204243, atol=1e-6)


def test_streams_keep_each_component_grid_and_time(
    ic_sources: Mapping[str, Fill],
) -> None:
    streams = run(toy_runner(ic_sources), 48)
    for name, grid in (("atmos", ATMOS_GRID), ("ocean", OCEAN_GRID)):
        for x in streams[name]:
            assert x["time"].values.tolist() == [T0]
            np.testing.assert_array_equal(x["lat"], grid.latitude)


def test_output_coords_match_what_runs(ic_sources: Mapping[str, Fill]) -> None:
    runner = toy_runner(ic_sources)
    coords = runner.output_coords(np.timedelta64(96, "h"))
    streams = run(runner, 96)
    for name, signature_ in coords.items():
        leads = np.concatenate([x["lead_time"].values for x in streams[name]])
        np.testing.assert_array_equal(signature_["lead_time"].values, leads)
        assert "time" in signature_.attrs["earth2studio_dynamic_dims"]


def test_short_items_skip_slow_components(ic_sources: Mapping[str, Fill]) -> None:
    runner = toy_runner(ic_sources)
    streams = run(runner, 24)
    assert list(series(streams["ocean"])) == [0]
    assert list(series(streams["atmos"])) == [0, 6, 12, 18, 24]
    assert list(runner.output_coords(np.timedelta64(0, "h"))) == ["atmos", "ocean"]


def test_lagging_and_ordering_are_derived(ic_sources: Mapping[str, Fill]) -> None:
    text = toy_runner(ic_sources).describe(np.timedelta64(96, "h"))
    lines = text.splitlines()
    # The held edge reads the ocean's last published frame; the exact edge waits
    # for the atmosphere's chunk at +48h and reduces +6h..+48h.
    assert any(
        "atmos  step" in line and "ocean at +42h from +0h" in line for line in lines
    )
    assert any(
        "atmos  step" in line and "ocean at +48h" in line and "from" not in line
        for line in lines
    )
    ocean_line = next(line for line in lines if "ocean  initialize" in line)
    assert "atmos at +48h from +6h..+48h" in ocean_line
    order = [line.split()[1] for line in lines if line.strip().startswith("+48h")]
    assert order == ["atmos", "ocean"]
    assert "ocean -> atmos forcing[0] (hold, regridded): sst" in text


def test_data_requests_list_every_fetch(ic_sources: Mapping[str, Fill]) -> None:
    runner = toy_runner(ic_sources)
    requests = runner.data_requests(WorkItem(T0, np.timedelta64(96, "h")))
    assert [r.source for r in requests] == [ic_sources["atmos"], ic_sources["ocean"]]
    assert [list(r.variable) for r in requests] == [["z1000"], ["sst"]]
    run(runner, 96)
    assert len(ic_sources["atmos"].calls) == len(ic_sources["ocean"].calls) == 1


# -- feedback --------------------------------------------------------------------


def _pair(time: str) -> dict:
    """Two 6 h models each forced by the other's frame at the output valid time."""
    left = _Toy("a", "b", ATMOS_GRID, 6, 1.0, 1.0, forcing_lead=6)
    right = _Toy("b", "a", ATMOS_GRID, 6, 0.0, 0.5, forcing_lead=6)
    sources = {
        "left": Fill(ATMOS_GRID, {"a": 0.0}),
        "right": Fill(ATMOS_GRID, {"b": 1.0}),
    }
    connectors = [Connector("right", "left", time=time), Connector("left", "right")]
    return {
        "components": {"left": left, "right": right},
        "connectors": connectors,
        "sources": sources,
    }


def test_hold_breaks_the_cycle() -> None:
    streams = run(CoupledRunner(**_pair("hold")), 12)
    a, b = series(streams["left"]), series(streams["right"])
    # left holds right's frame from the previous step; right reads left's
    # fresh frame at the same valid time: a6 = 0 + 1 + 1, b6 = 1 + 0.5 * a6,
    # a12 = a6 + 1 + b6, b12 = b6 + 0.5 * a12.
    assert a == pytest.approx({0: 0.0, 6: 2.0, 12: 5.0})
    assert b == pytest.approx({0: 1.0, 6: 2.0, 12: 4.5})


# -- diagnostics -------------------------------------------------------------------


def test_diagnostics_run_when_inputs_arrive(ic_sources: Mapping[str, Fill]) -> None:
    double = Double()
    runner = CoupledRunner(
        {"atmos": atmosphere(), "double": double},
        [Connector("atmos", "double")],
        sources={"atmos": (ic_sources["atmos"], Fill(ATMOS_GRID, {"sst": 2.0}))},
    )
    streams = run(runner, 24)
    z, z2 = series(streams["atmos"]), series(streams["double"])
    assert list(z2) == list(z) == [0, 6, 12, 18, 24]
    assert z2 == pytest.approx({k: 2 * v for k, v in z.items()})
    assert double.calls == 5
    leads = runner.output_coords(np.timedelta64(24, "h"))["double"]["lead_time"]
    assert [int(v // H) for v in leads.values] == [0, 6, 12, 18, 24]


@pytest.mark.parametrize("members", [(), (2, 5)])
def test_diagnostic_receives_valid_time(
    ic_sources: Mapping[str, Fill], members: tuple[int, ...]
) -> None:
    seen = []

    class _TimedDouble(Double):
        """Same input layout as CorrDiffCosmoEra5."""

        def input_coords(self) -> CoordinateSystem:
            return coord_array(
                ("batch", "time", "variable", "lat", "lon"),
                {"variable": ["z1000"]},
                dynamic=("batch", "time"),
                grid=self.grid,
            )

        @batch_func()
        def __call__(self, x: xr.DataArray) -> xr.DataArray:
            seen.append(x["time"].values[0])
            return super().__call__(x)

    runner = CoupledRunner(
        {"atmos": atmosphere(), "double": _TimedDouble()},
        [Connector("atmos", "double")],
        sources={"atmos": (ic_sources["atmos"], Fill(ATMOS_GRID, {"sst": 2.0}))},
    )
    start = T0 + 21 * H
    item = WorkItem(start, 12 * H, members)
    frames = [step["double"] for step in runner.run_item(item) if "double" in step]
    leads = np.array([0, 6, 12]) * H
    np.testing.assert_array_equal(seen, start + leads)
    for frame, lead in zip(frames, leads, strict=True):
        np.testing.assert_array_equal(frame["time"], [start])
        np.testing.assert_array_equal(frame["lead_time"], [lead])
        if members:
            np.testing.assert_array_equal(frame["ensemble"], members)
    assert series(frames) == pytest.approx({0: 0.0, 6: 2.4, 12: 4.8})


def test_diagnostic_output_feeds_a_consumer(ic_sources: Mapping[str, Fill]) -> None:
    consumer = _Toy("sst", "z2:mean:48h", OCEAN_GRID, 48, 0.0, 0.01, forcing_lead=48)
    runner = CoupledRunner(
        {"atmos": atmosphere(), "double": Double(), "ocean": consumer},
        [
            Connector("atmos", "double"),
            Connector(
                "double", "ocean", regridder=NearestRegridder(ATMOS_GRID, OCEAN_GRID)
            ),
        ],
        sources={
            "atmos": (ic_sources["atmos"], Fill(ATMOS_GRID, {"sst": 2.0})),
            "ocean": ic_sources["ocean"],
        },
    )
    sst = series(run(runner, 48)["ocean"])
    # z2 = 2 * z over (0h, 48h], with z = 1.2 per 6 h step: mean 2 * 5.4
    np.testing.assert_allclose(sst[48], 2.0 + 0.01 * 10.8, atol=1e-6)


# -- stateful assimilation with sparse observations --------------------------------


@pytest.mark.parametrize("with_observations", [True, False])
def test_observations_nudge_only_when_present(with_observations: bool) -> None:
    bucket = Bucket()
    observations = Observations() if with_observations else None
    runner = CoupledRunner(
        {"rain": Rain(), "soil": bucket},
        [Connector("rain", "soil")],
        sources={
            "rain": Fill(ATMOS_GRID, {"tp": 2.0}),
            "soil": (Fill(ATMOS_GRID, {"swvl1": 0.1}), None, observations),
        },
    )
    soil = series(run(runner, 96)["soil"])
    assert bucket.observed == [False, False, with_observations, False]
    expected = {0: 0.1, 24: 0.108, 48: 0.116, 72: 0.124, 96: 0.132}
    if observations is not None:
        expected.update({72: 0.262, 96: 0.27})
        assert [int((t - T0) // H) for t in observations.requests] == [24, 48, 72, 96]
    assert soil == pytest.approx(expected, abs=1e-6)
    # data_requests describes fetch_data calls only; DataFrame fetches are not.
    requests = runner.data_requests(WorkItem(T0, np.timedelta64(96, "h")))
    assert all(r.source is not observations for r in requests)
    assert len(requests) == 2


def test_a_consumer_initializes_once_its_window_is_complete() -> None:
    runner = CoupledRunner(
        {"rain": Rain(), "soil": Bucket()},
        [Connector("rain", "soil")],
        sources={
            "rain": Fill(ATMOS_GRID, {"tp": 2.0}),
            "soil": (Fill(ATMOS_GRID, {"swvl1": 0.1}), None, Observations()),
        },
    )
    lines = runner.describe(np.timedelta64(24, "h")).splitlines()
    soil = next(line for line in lines if "soil" in line and "initialize" in line)
    assert soil.split()[0] == "+24h"
    assert "rain at +24h from +6h..+24h" in soil


# -- history before the item time ------------------------------------------------


class _Windowed(_Toy):
    """Toy whose forcing window starts 6 h before the item time."""

    def forcing_coords(self) -> CoordinateSystem:
        return signature([self.forcing], self.grid, [-6, 0])


def test_frames_before_the_item_time_come_from_the_slot_source() -> None:
    history = Fill(ATMOS_GRID, {"z1000": 10.0})
    consumer = _Windowed("q", "z1000", ATMOS_GRID, 6, 0.0, 1.0)
    runner = CoupledRunner(
        {"atmos": atmosphere(), "consumer": consumer},
        [Connector("atmos", "consumer")],
        sources={
            "atmos": (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 2.0})),
            "consumer": (Fill(ATMOS_GRID, {"q": 0.0}), history),
        },
    )
    q = series(run(runner, 6)["consumer"])
    assert q[6] == pytest.approx(5.0)  # mean of history 10 at -6h and atmos 0 at +0h
    assert history.calls == [([T0 - 6 * H], ["z1000"])]
    requests = runner.data_requests(WorkItem(T0, np.timedelta64(6, "h")))
    assert [r.lead_time.tolist() for r in requests if r.source is history] == [
        [np.timedelta64(-6 * 3600 * 10**9, "ns")]
    ]


# -- chunks and delays ---------------------------------------------------------------


class _Chunked(Rain):
    """Model publishing two 3 h frames per 6 h step: tp = 2, then 4."""

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        leads = input_coords["lead_time"].values[-1:] + np.array([3, 6]) * H
        return coord_array_like(input_coords, {"lead_time": leads})

    def _advance(self, x: xr.DataArray) -> xr.DataArray:
        last = x.isel(lead_time=[-1])
        frames = [last * 0 + 2.0, last * 0 + 4.0]
        y = xr.concat(frames, dim="lead_time")
        return y.assign_coords(
            lead_time=last["lead_time"].values[-1] + np.array([3, 6]) * H
        )


def test_consumers_wait_for_multi_lead_chunks() -> None:
    consumer = _Toy("q", "tp", ATMOS_GRID, 3, 0.0, 1.0)
    runner = CoupledRunner(
        {"rain": _Chunked(), "consumer": consumer},
        [Connector("rain", "consumer")],
        sources={
            "rain": Fill(ATMOS_GRID, {"tp": 1.0}),
            "consumer": Fill(ATMOS_GRID, {"q": 0.0}),
        },
    )
    lines = runner.describe(np.timedelta64(12, "h")).splitlines()
    # The +6h chunk carries the +3h frame the consumer's second step needs.
    assert next(line for line in lines if "consumer  step" in line).split()[0] == "+6h"
    q = series(run(runner, 12)["consumer"])
    assert q == pytest.approx({0: 0.0, 3: 1.0, 6: 3.0, 9: 7.0, 12: 9.0})


# -- equivalence with the single-model runner ----------------------------------------


def test_a_lone_forced_model_matches_prognostic_runner() -> None:
    sources = (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 3.0}))
    coupled = series(
        run(CoupledRunner({"atmos": atmosphere()}, sources={"atmos": sources}), 18)[
            "atmos"
        ]
    )
    single = PrognosticRunner(atmosphere(), sources[0], forcing=sources[1:])
    direct = {
        int(s["forecast"]["lead_time"].values[-1] // H): float(s["forecast"].mean())
        for s in single.run_item(WorkItem(T0, np.timedelta64(18, "h")))
    }
    assert coupled == pytest.approx(direct)


@pytest.mark.parametrize("hook", ["front_hook", "rear_hook"])
def test_iterator_hooks_are_not_run_and_warn(hook: str) -> None:
    model = atmosphere()
    setattr(model, hook, lambda y: y + 100)
    sources = (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 3.0}))
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(message), level="WARNING")
    try:
        runner = CoupledRunner({"atmos": model}, sources={"atmos": sources})
    finally:
        logger.remove(handler)
    assert any(f"does not run {hook}" in m for m in messages)
    # z1000 <- z1000 + 1.3 per 6 h step (sst = 3); the hook is not applied.
    assert series(run(runner, 18)["atmos"]) == pytest.approx(
        {0: 0.0, 6: 1.3, 12: 2.6, 18: 3.9}
    )


def test_default_hooks_do_not_warn() -> None:
    sources = (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 3.0}))
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(message), level="WARNING")
    try:
        CoupledRunner({"atmos": atmosphere()}, sources={"atmos": sources})
    finally:
        logger.remove(handler)
    assert not any("hook" in m for m in messages)


# -- final lead time and history ---------------------------------------------------


def test_final_lead_time_must_fall_where_an_output_is_due(
    ic_sources: Mapping[str, Fill],
) -> None:
    runner = toy_runner(ic_sources)
    for hours in (100, 7):
        final = np.timedelta64(hours, "h")
        with pytest.raises(ValueError, match="finest component step is 6h"):
            list(runner.run_item(WorkItem(T0, final)))
        with pytest.raises(ValueError, match="not a lead time"):
            runner.output_coords(final)
        with pytest.raises(ValueError, match="not a lead time"):
            runner.describe(final)
    assert list(series(run(runner, 96)["atmos"]))[-1] == 96


def _long_window_runner() -> CoupledRunner:
    """Two 6 h models; ``b`` reads a 48 h mean of ``a``'s ``z1000``."""
    source = Fill(ATMOS_GRID, {"z1000": 0.0, "sst": 2.0})
    a = _Toy("z1000", "sst", ATMOS_GRID, 6, 1.0, 0.1)
    b = _Toy("sst", "z1000:mean:48h", ATMOS_GRID, 6, 0.0, 0.01, forcing_lead=6)
    return CoupledRunner(
        {"a": a, "b": b},
        [Connector("a", "b")],
        sources={"a": (source, source), "b": (source, source)},
    )


def test_reduction_window_beyond_kept_history_names_the_history() -> None:
    # Documented limit: the dry run keeps too little history for a 48 h window
    # read by a 6 h consumer, so the run fails partway with a clear message.
    runner = _long_window_runner()
    assert list(series(run(runner, 24)["b"]))[-1] == 24
    with pytest.raises(CouplingError, match="history the runner keeps"):
        run(runner, 96)


def _background() -> _Toy:
    """Atmosphere initialized from a background 9 h before the analysis time."""
    return _Toy("z1000", "sst", ATMOS_GRID, 3, 1.0, 0.1, background=9)


def test_background_steps_at_forecast_cadence() -> None:
    sources = (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 3.0}))
    runner = CoupledRunner({"atmos": _background()}, sources={"atmos": sources})
    node = runner.nodes["atmos"]
    assert node.cadence == int(np.timedelta64(3, "h") // np.timedelta64(1, "ns"))
    assert (node.ic_lead, node.ic_slots) == (0, ())
    coupled = series(run(runner, 9)["atmos"])
    assert list(coupled) == [3, 6, 9]
    leads = runner.output_coords(np.timedelta64(9, "h"))["atmos"]["lead_time"]
    assert [int(v // H) for v in leads.values] == [3, 6, 9]
    single = PrognosticRunner(_background(), sources[0], forcing=sources[1:])
    direct = {
        int(s["forecast"]["lead_time"].values[-1] // H): float(s["forecast"].mean())
        for s in single.run_item(WorkItem(T0, np.timedelta64(9, "h")))
    }
    assert coupled == pytest.approx(direct)


# -- seeding and devices ---------------------------------------------------------------


class _Stochastic(_Toy):
    stochastic = True

    def __init__(self) -> None:
        super().__init__("z1000", "sst", ATMOS_GRID, 6, 1.0, 0.1)
        self.seeds: list[int] = []

    def set_rng(self, seed: int, reset: bool = True) -> None:
        self.seeds.append(seed)


def test_stochastic_components_are_seeded_per_member() -> None:
    from earth2studio.run.work import member_seed

    model = _Stochastic()
    sources = (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 2.0}))
    runner = CoupledRunner({"atmos": model}, sources={"atmos": sources}, seed=3)
    item = WorkItem(T0, np.timedelta64(6, "h"), member_ids=(4,))
    list(runner.run_item(item))
    assert model.seeds == [member_seed(3 + zlib.crc32(b"atmos"), item.time, 4)]
    # A batch is seeded once, from its first member.
    list(runner.run_item(WorkItem(T0, np.timedelta64(6, "h"), member_ids=(7, 8))))
    assert model.seeds[-1] == member_seed(3 + zlib.crc32(b"atmos"), item.time, 7)


def test_stochastic_components_draw_independent_seeds() -> None:
    a, b = _Stochastic(), _Stochastic()
    sources = (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 2.0}))
    runner = CoupledRunner({"a": a, "b": b}, sources={"a": sources, "b": sources})
    item = WorkItem(T0, np.timedelta64(6, "h"), member_ids=(1,))
    list(runner.run_item(item))
    list(runner.run_item(item))
    assert a.seeds[0] != b.seeds[0]
    assert a.seeds[0] == a.seeds[1] and b.seeds[0] == b.seeds[1]


def test_to_moves_models_and_regridders(ic_sources: Mapping[str, Fill]) -> None:
    runner = toy_runner(ic_sources)
    assert runner.to(torch.device("cpu")) is runner
    assert runner.device == torch.device("cpu")
    assert len(runner.regridders) == 2


# -- validation ---------------------------------------------------------------------


def _atmos_ocean(*connectors: Connector, **kwargs: object) -> CoupledRunner:
    return CoupledRunner(
        {"atmos": atmosphere(), "ocean": ocean()}, list(connectors), **kwargs  # type: ignore[arg-type]
    )


def test_recommended_sources_are_built_only_when_a_fetch_needs_one() -> None:
    calls = []

    def recommend() -> tuple[Fill, Fill]:
        calls.append(1)
        return Fill(ATMOS_GRID, {"z1000": 1.0}), Fill(ATMOS_GRID, {"sst": 2.0})

    atmos = atmosphere()
    atmos.default_sources = recommend  # type: ignore[attr-defined]
    given = (Fill(ATMOS_GRID, {"z1000": 1.0}), Fill(ATMOS_GRID, {"sst": 2.0}))
    CoupledRunner({"atmos": atmos}, sources={"atmos": given})
    assert not calls
    runner = CoupledRunner({"atmos": atmos}, sources={"atmos": given[0]})
    assert len(calls) == 1
    list(runner.run_item(WorkItem(T0, 12 * H)))
    assert len(calls) == 1


# -- components are ordinary models ------------------------------------------------


@pytest.mark.parametrize(
    "model", [atmosphere(), ocean(), Rain()], ids=["atmos", "ocean", "rain"]
)
def test_components_are_conformant_prognostic_models(model: _Toy) -> None:
    from earth2studio.models.conformance import check_prognostic_contract

    skipped = check_prognostic_contract(model)  # type: ignore[arg-type]
    assert all(rule.split(":")[0] in {"P14", "P21"} for rule in skipped)


def test_diagnostic_component_is_conformant() -> None:
    from earth2studio.models.conformance import check_diagnostic_contract

    skipped = check_diagnostic_contract(Double())  # type: ignore[arg-type]
    assert all(rule.split(":")[0] == "D10" for rule in skipped)


# -- several output slots -------------------------------------------------------------


class _TwoSlots(PrognosticMixin):
    """6 h model with output slots on two grids.

    With ``derived=False`` both slots are state: ``z1000`` on the atmosphere grid
    gains 1 and ``sst`` on the ocean grid gains 0.5 per step. With
    ``derived=True`` the second slot is output-only: ``zbar``, the mean of the
    new ``z1000``, on the ocean grid.
    """

    def __init__(self, derived: bool = False, ocean_step: int = 6) -> None:
        self.derived, self.ocean_step = derived, ocean_step

    def input_coords(self) -> CoordinateSystem | tuple[CoordinateSystem, ...]:
        atmos = signature(["z1000"], ATMOS_GRID)
        return atmos if self.derived else (atmos, signature(["sst"], OCEAN_GRID))

    def output_coords(self, *inputs: CoordinateSystem) -> tuple[CoordinateSystem, ...]:
        lead = inputs[0]["lead_time"].values[-1:]
        atmos = coord_array_like(inputs[0], {"lead_time": lead + 6 * H})
        second = signature(["zbar"] if self.derived else ["sst"], OCEAN_GRID)
        second = coord_array_like(second, {"lead_time": lead + self.ocean_step * H})
        return atmos, second

    def _advance(self, *x: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        z = x[0].isel(lead_time=[-1]) + 1.0
        z = z.assign_coords(lead_time=z["lead_time"] + 6 * H)
        if self.derived:
            template = Fill(OCEAN_GRID, {"zbar": 0.0})(
                z["time"].values, np.array(["zbar"])
            ).expand_dims(lead_time=z["lead_time"].values, axis=1)
            return z, template + float(z.mean())
        sst = x[1].isel(lead_time=[-1]) + 0.5
        return z, sst.assign_coords(lead_time=z["lead_time"].values)

    def initialize(self, *x: xr.DataArray) -> tuple[tuple, None]:  # type: ignore[override]
        return self._advance(*x), None

    def step(self, *y: xr.DataArray, state: None = None) -> tuple[tuple, None]:  # type: ignore[override]
        return self._advance(*y), None

    def to(self, device: torch.device) -> "_TwoSlots":
        return self


def _two_slot_sources() -> tuple[Fill, Fill]:
    return Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(OCEAN_GRID, {"sst": 2.0})


def test_each_output_slot_is_its_own_stream() -> None:
    sst_reader = _Toy("q", "sst", OCEAN_GRID, 6, 0.0, 1.0)
    runner = CoupledRunner(
        {"model": _TwoSlots(), "reader": sst_reader},
        [Connector("model", "reader")],  # sst lives in slot 1, on the ocean grid
        sources={"model": _two_slot_sources(), "reader": Fill(OCEAN_GRID, {"q": 0.0})},
    )
    streams = run(runner, 12)
    assert set(streams) == {"model.0", "model.1", "reader"}
    assert series(streams["model.0"]) == pytest.approx({0: 0.0, 6: 1.0, 12: 2.0})
    assert series(streams["model.1"]) == pytest.approx({0: 2.0, 6: 2.5, 12: 3.0})
    # reader adds the sst valid at its state's time: 2.0, then 2.5.
    assert series(streams["reader"]) == pytest.approx({0: 0.0, 6: 2.0, 12: 4.5})
    coords = runner.output_coords(np.timedelta64(12, "h"))
    np.testing.assert_array_equal(coords["model.1"]["lat"], OCEAN_GRID.latitude)
    assert "streams model.0, model.1" in runner.describe(np.timedelta64(6, "h"))


def test_output_only_slots_start_at_the_first_chunk() -> None:
    runner = CoupledRunner(
        {"model": _TwoSlots(derived=True)},
        sources={"model": Fill(ATMOS_GRID, {"z1000": 0.0})},
    )
    streams = run(runner, 12)
    assert list(series(streams["model.0"])) == [0, 6, 12]
    assert series(streams["model.1"]) == pytest.approx({6: 1.0, 12: 2.0})
    leads = runner.output_coords(np.timedelta64(12, "h"))["model.1"]["lead_time"]
    assert [int(v // H) for v in leads.values] == [6, 12]


def test_outputs_on_another_grid_start_at_the_first_chunk() -> None:
    class _Regridding(_Toy):
        """Takes ``z1000`` on the atmosphere grid and outputs it on the ocean's."""

        def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
            leads = input_coords["lead_time"].values[-1:] + 6 * H
            return signature(["z1000"], OCEAN_GRID, [int(leads[0] // H)])

    model = _Regridding("z1000", "sst", ATMOS_GRID, 6, 1.0, 0.1)
    runner = CoupledRunner(
        {"model": model},
        sources={
            "model": (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 0.0}))
        },
    )
    assert runner.nodes["model"].ic_slots == ()
    leads = runner.output_coords(np.timedelta64(12, "h"))["model"]["lead_time"]
    assert [int(v // H) for v in leads.values] == [6, 12]


class _Pair:
    """Diagnostic reading ``z1000`` and ``sst`` on the atmosphere grid."""

    stochastic = False

    def input_coords(self) -> tuple[CoordinateSystem, CoordinateSystem]:
        return signature(["z1000"], ATMOS_GRID), signature(["sst"], ATMOS_GRID)

    def output_coords(
        self, z: CoordinateSystem, sst: CoordinateSystem
    ) -> CoordinateSystem:
        return coord_array_like(z, {"variable": ["zs"]})

    def to(self, device: torch.device) -> "_Pair":
        return self

    def __call__(self, z: xr.DataArray, sst: xr.DataArray) -> xr.DataArray:
        return (z + sst.values).assign_coords(variable=["zs"])


def test_diagnostic_time_layout_is_per_slot(ic_sources: Mapping[str, Fill]) -> None:
    class _MixedTimes(_Pair):
        def input_coords(self) -> tuple[CoordinateSystem, CoordinateSystem]:
            return signature(["z1000"], ATMOS_GRID), signature(
                ["sst"], ATMOS_GRID, None
            )

        def __call__(self, z: xr.DataArray, sst: xr.DataArray) -> xr.DataArray:
            assert "lead_time" not in sst.dims
            np.testing.assert_array_equal(z["time"], [T0])
            np.testing.assert_array_equal(sst["time"], T0 + z["lead_time"].values)
            return super().__call__(z, sst)

    runner = CoupledRunner(
        {"atmos": atmosphere(), "pair": _MixedTimes()},
        [Connector("atmos", "pair", slot=0)],
        sources={
            "atmos": (ic_sources["atmos"], Fill(ATMOS_GRID, {"sst": 2.0})),
            "pair": (None, Fill(ATMOS_GRID, {"sst": 3.0})),
        },
    )
    assert series(run(runner, 6)["pair"]) == pytest.approx({0: 3.0, 6: 4.2})


@pytest.mark.parametrize("reverse", [False, True])
def test_diagnostic_spacing_follows_its_slowest_exact_input(
    ic_sources: Mapping[str, Fill], reverse: bool
) -> None:
    feeds = [
        Connector("atmos", "pair", slot=0),
        Connector("ocean", "pair", slot=1, regridder=TO_ATMOS),
    ]
    runner = CoupledRunner(
        {"atmos": atmosphere(), "ocean": ocean(), "pair": _Pair()},
        [
            Connector("ocean", "atmos", time="hold", regridder=TO_ATMOS),
            Connector("atmos", "ocean", regridder=TO_OCEAN),
            *(feeds[::-1] if reverse else feeds),
        ],
        sources=dict(ic_sources),
    )
    assert runner.spacing["pair"] == runner.spacing["ocean"]
    assert list(series(run(runner, 96)["pair"])) == [0, 48, 96]


def test_input_history_on_another_grid_is_not_published() -> None:
    class _Coarsen(_Toy):
        """Takes ``z1000`` on the atmosphere grid and outputs its mean on the ocean's."""

        def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
            leads = input_coords["lead_time"].values[-1:] + 6 * H
            return signature(["z1000"], OCEAN_GRID, [int(leads[0] // H)])

        def _advance(self, x: xr.DataArray, forcing: xr.DataArray) -> xr.DataArray:
            out = self.output_coords(x)
            value = float(x.isel(lead_time=-1).mean()) + 1
            out = coord_array_like(out, {"time": x["time"].values})
            return xr.DataArray(
                np.full(out.shape, value, dtype=np.float32),
                dims=out.dims,
                coords=out.coords,
            )

    consumer = _Toy("sst", "z1000", OCEAN_GRID, 6, 0.0, 0.01)
    runner = CoupledRunner(
        {"coarse": _Coarsen("z1000", "sst", ATMOS_GRID, 6, 0.0, 0.0), "sea": consumer},
        [Connector("coarse", "sea")],
        sources={
            "coarse": (
                Fill(ATMOS_GRID, {"z1000": 0.0}),
                Fill(ATMOS_GRID, {"sst": 0.0}),
            ),
            "sea": (Fill(OCEAN_GRID, {"sst": 2.0}), Fill(OCEAN_GRID, {"z1000": 7.0})),
        },
    )
    # The consumer's lead-zero forcing comes from its source, not the producer's
    # atmosphere-grid input; later forcing comes from the producer.
    sst = series(run(runner, 12)["sea"])
    np.testing.assert_allclose([sst[6], sst[12]], [2.07, 2.08], atol=1e-6)


class _Both(Double):
    """Diagnostic with two output slots: ``z2`` and ``z3``."""

    def output_coords(self, input_coords: CoordinateSystem) -> tuple:  # type: ignore[override]
        return super().output_coords(input_coords), coord_array_like(
            input_coords, {"variable": ["z3"]}
        )

    def __call__(self, x: xr.DataArray) -> tuple:  # type: ignore[override]
        return super().__call__(x), (3 * x).assign_coords(variable=["z3"])


def test_diagnostics_may_have_several_output_slots(
    ic_sources: Mapping[str, Fill],
) -> None:
    runner = CoupledRunner(
        {"atmos": atmosphere(), "both": _Both()},
        [Connector("atmos", "both")],
        sources={"atmos": (ic_sources["atmos"], Fill(ATMOS_GRID, {"sst": 2.0}))},
    )
    streams = run(runner, 6)
    assert series(streams["both.0"]) == pytest.approx({0: 0.0, 6: 2.4})
    assert series(streams["both.1"]) == pytest.approx({0: 0.0, 6: 3.6})


# -- windows that start at the item time -----------------------------------------


class _Decoded(_Toy):
    """6 h atmosphere whose input carries ``aux``, which its output drops.

    Its outputs differ from its inputs, so it publishes no +0h frame.
    """

    def input_coords(self) -> CoordinateSystem:
        return signature(["z1000", "aux"], self.grid)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        leads = input_coords["lead_time"].values[-1:] + self.hours * H
        return coord_array_like(
            input_coords, {"lead_time": leads, "variable": ["z1000"]}
        )

    def _advance(self, x: xr.DataArray, forcing: xr.DataArray) -> xr.DataArray:
        self.seen.append(list(forcing["lead_time"].values))
        y = x.isel(lead_time=[-1]).sel(variable=["z1000"]) + 1.0
        return y.assign_coords(lead_time=y["lead_time"] + self.hours * H)


def _decoded_ocean() -> tuple[CoupledRunner, Fill]:
    forcing = Fill(OCEAN_GRID, {"z1000": 10.0})
    # A 48 h mean over (T - 54h, T - 6h] reads +0h..+42h at +48h, so its +0h
    # frame precedes the atmosphere's first output.
    ocean_ = _Toy(
        "sst", "z1000:mean:-54h:-6h", OCEAN_GRID, 48, 0.0, 0.01, forcing_lead=48
    )
    runner = CoupledRunner(
        {"atmos": _Decoded("z1000", "sst", ATMOS_GRID, 6, 1.0, 0.0), "ocean": ocean_},
        [Connector("atmos", "ocean", regridder=TO_OCEAN)],
        sources={
            "atmos": (
                Fill(ATMOS_GRID, {"z1000": 0.0, "aux": 0.0}),
                Fill(ATMOS_GRID, {"sst": 2.0}),
            ),
            "ocean": (Fill(OCEAN_GRID, {"sst": 2.0}), forcing),
        },
    )
    return runner, forcing


def test_window_frames_before_the_first_output_come_from_the_source() -> None:
    runner, forcing = _decoded_ocean()
    plan = runner.describe(np.timedelta64(48, "h"))
    assert "atmos at +48h from +0h..+42h + source" in plan
    sst = series(run(runner, 48)["ocean"])
    # The +0h frame of the 48 h mean comes from the ocean's forcing source (10);
    # the atmosphere supplies +6h..+42h = 1..7: mean (10 + 28) / 8 = 4.75.
    np.testing.assert_allclose(sst[48], 2.0 + 0.01 * 4.75, atol=1e-6)
    assert [(list(v), t) for t, v in forcing.calls] == [(["z1000"], [T0])]
    requests = runner.data_requests(WorkItem(T0, np.timedelta64(48, "h")))
    backfill = [r for r in requests if r.source is forcing]
    assert [list(r.variable) for r in backfill] == [["z1000"]]
    assert list(backfill[0].lead_time) == [np.timedelta64(0, "ns")]


# -- several producers per slot ---------------------------------------------------


class _Mixed(_Toy):
    """6 h consumer: ``v <- v + z1000 + tp + c``, one forcing slot, three labels."""

    def forcing_coords(self) -> CoordinateSystem:
        return signature(["z1000", "tp", "c"], self.grid)

    def _advance(self, x: xr.DataArray, forcing: xr.DataArray) -> xr.DataArray:
        self.seen.append(list(forcing["variable"].values))
        total = sum(float(forcing.sel(variable=v).mean()) for v in ("z1000", "tp", "c"))
        y = x.isel(lead_time=[-1]) + total
        return y.assign_coords(lead_time=y["lead_time"] + self.hours * H)


def test_a_slot_takes_labels_from_several_producers_and_its_source() -> None:
    mixed = _Mixed("v", "unused", ATMOS_GRID, 6, 0.0, 0.0)
    runner = CoupledRunner(
        {"atmos": atmosphere(), "rain": Rain(), "mix": mixed},
        [
            Connector("atmos", "mix", variables=["z1000"]),
            Connector("rain", "mix", variables=["tp"]),
        ],
        sources={
            "atmos": (Fill(ATMOS_GRID, {"z1000": 0.0}), Fill(ATMOS_GRID, {"sst": 2.0})),
            "rain": Fill(ATMOS_GRID, {"tp": 0.0}),
            "mix": (Fill(ATMOS_GRID, {"v": 0.0}), Fill(ATMOS_GRID, {"c": 0.5})),
        },
    )
    plan = runner.describe(np.timedelta64(6, "h"))
    assert "forcing[0] <- atmos at +0h, rain at +0h + source" in plan
    assert "atmos -> mix forcing[0] (exact): z1000" in plan
    v = series(run(runner, 12)["mix"])
    # Each call reads the producers at its state's valid time: z1000 and tp are
    # 0 initially, then 1.2 (1 + 0.1 * sst) and 2 at +6h; c is 0.5 throughout.
    assert v == pytest.approx({0: 0.0, 6: 0.5, 12: 0.5 + 1.2 + 2.0 + 0.5})
    assert mixed.seen[0] == ["z1000", "tp", "c"]


# -- invalid couplings ------------------------------------------------------------


class _Duplicate(_TwoSlots):
    def output_coords(self, *inputs: CoordinateSystem) -> tuple:
        atmos, _ = super().output_coords(*inputs)
        return atmos, atmos


def _atmos_ocean(*connectors: Connector) -> CoupledRunner:
    return CoupledRunner({"atmos": atmosphere(), "ocean": ocean()}, list(connectors))


IC_SOURCES = {
    "atmos": Fill(ATMOS_GRID, {"z1000": 0.0, "sst": 2.0}),
    "ocean": Fill(OCEAN_GRID, {"sst": 2.0, "z1000": 0.0}),
}

INVALID = [
    # Components and sources
    (lambda: CoupledRunner({}), "at least one component"),
    (lambda: CoupledRunner({"x": object()}), "neither"),
    (lambda: CoupledRunner({"double": Double()}), "at least one stateful"),
    (
        lambda: CoupledRunner(
            {"atmos": atmosphere()}, sources={"atmo": Fill(ATMOS_GRID, {})}
        ),
        "unknown component 'atmo'",
    ),
    (
        lambda: CoupledRunner(
            {"atmos": atmosphere()}, sources={"atmos": Fill(ATMOS_GRID, {})}
        ),
        r"'atmos' forcing\[0\] needs a source",
    ),
    (
        lambda: CoupledRunner({"model": _TwoSlots(ocean_step=48)}),
        "different lead times.*split",
    ),
    (
        lambda: CoupledRunner({"model": _TwoSlots(), "model.0": atmosphere()}),
        r"\['model.0'\] are used twice",
    ),
    (
        lambda: CoupledRunner(
            {"model": _Duplicate(), "double": Double()}, [Connector("model", "double")]
        ),
        r"'z1000' in output slots \[0, 1\]",
    ),
    # Connectors
    (
        lambda: _atmos_ocean(Connector("atmos", "oceans")),
        "unknown component 'oceans'; did you mean 'ocean'",
    ),
    (
        lambda: _atmos_ocean(Connector("atmos", "ocean", slot=1, regridder=TO_OCEAN)),
        "no time-varying",
    ),
    (
        lambda: _atmos_ocean(
            Connector("atmos", "ocean", regridder=TO_OCEAN),
            Connector("atmos", "ocean", regridder=TO_OCEAN),
        ),
        r"both feed \['z1000:mean:48h'\]",
    ),
    (
        lambda: _atmos_ocean(Connector("atmos", "ocean")),
        "grids differ; pass a regridder",
    ),
    (
        lambda: _atmos_ocean(Connector("atmos", "ocean", regridder=TO_ATMOS)),
        r"source grid.*\(C5\)",
    ),
    (
        lambda: _atmos_ocean(
            Connector(
                "atmos", "ocean", regridder=NearestRegridder(ATMOS_GRID, ATMOS_GRID)
            )
        ),
        r"target grid.*\(C5\)",
    ),
    (
        lambda: _atmos_ocean(
            Connector("atmos", "ocean", time="hold", regridder=TO_OCEAN)
        ),
        "applies to plain labels",
    ),
    (
        lambda: _atmos_ocean(
            Connector("atmos", "ocean", variables={"z1000": "z100"}, regridder=TO_OCEAN)
        ),
        "does not publish 'z100'.*did you mean 'z1000'",
    ),
    (
        lambda: _atmos_ocean(
            Connector("atmos", "ocean", variables={"t2m": "z1000"}, regridder=TO_OCEAN)
        ),
        "names 't2m'",
    ),
    (
        lambda: CoupledRunner(
            {
                "atmos": atmosphere(),
                "ocean": _Toy(
                    "sst", "z1000:mean:45h", OCEAN_GRID, 48, 0.0, 0.01, forcing_lead=48
                ),
            },
            [Connector("atmos", "ocean", regridder=TO_OCEAN)],
        ),
        "cannot be reduced from frames every 6h",
    ),
    (
        lambda: CoupledRunner(
            {"atmos": atmosphere(), "double": Double()},
            [Connector("atmos", "double", time="hold")],
        ),
        "Diagnostic 'double' needs",
    ),
    # Schedules that cannot run
    (lambda: CoupledRunner(**_pair("exact")), r"cycle left -> right -> left.*hold"),
    (
        lambda: CoupledRunner(
            {"atmos": atmosphere(), "ocean": ocean()},
            [
                Connector("ocean", "atmos", regridder=TO_ATMOS),
                Connector("atmos", "ocean", regridder=TO_OCEAN),
            ],
            sources=IC_SOURCES,
        ),
        "cycle atmos -> ocean -> atmos",
    ),
    (
        lambda: CoupledRunner(
            {
                "atmos": atmosphere(),
                "ocean": _Toy("sst", "x", OCEAN_GRID, 48, 0.0, 0.0),
            },
            [Connector("ocean", "atmos", regridder=TO_ATMOS)],
            sources={
                "atmos": Fill(ATMOS_GRID, {"z1000": 0.0}),
                "ocean": (Fill(OCEAN_GRID, {"sst": 2.0}), Fill(OCEAN_GRID, {"x": 0.0})),
            },
        ),
        r"'ocean' publishes no frame for 'sst'",
    ),
]


@pytest.mark.parametrize("build, match", INVALID)
def test_invalid_couplings_fail_at_construction(build, match: str) -> None:
    with pytest.raises(CouplingError, match=match):
        build()


# -- member-aware sources ----------------------------------------------------------


class _MemberFill(Fill):
    """Ensemble-aware ``Fill``: member ``k`` adds ``k`` to every value."""

    def __init__(self, grid, values) -> None:  # type: ignore[no-untyped-def]
        super().__init__(grid, values)
        self.ensembles: list[list | None] = []

    def __call__(  # type: ignore[override]
        self, time: np.ndarray, variable: np.ndarray, member: list | None = None
    ) -> xr.DataArray:
        x = super().__call__(time, variable)
        self.ensembles.append(None if member is None else list(member))
        if member is None:
            return x
        members = np.asarray(member)
        offset = xr.DataArray(members.astype(np.float32), dims="ensemble")
        return (x + offset).assign_coords(ensemble=members)


def _toy(sources: Mapping[str, Fill], **kwargs: object) -> CoupledRunner:
    return CoupledRunner(
        {"atmos": atmosphere(), "ocean": ocean()},
        [
            Connector("ocean", "atmos", time="hold", regridder=TO_ATMOS),
            Connector("atmos", "ocean", regridder=TO_OCEAN),
        ],
        sources=dict(sources),
        **kwargs,  # type: ignore[arg-type]
    )


def test_members_read_their_source_member(ic_sources: Mapping[str, Fill]) -> None:
    atmos = _MemberFill(ATMOS_GRID, {"z1000": 0.0, "sst": 2.0})
    runner = _toy({**ic_sources, "atmos": atmos}, source_member=lambda m: m + 1)
    item = WorkItem(T0, np.timedelta64(96, "h"), member_ids=(2,))
    streams: dict[str, list[xr.DataArray]] = {}
    for step in runner.run_item(item):
        for name, x in step.items():
            streams.setdefault(name, []).append(x)
    # Member 2 reads source member 3: as if the atmosphere started from z1000 = 3.
    reference = run(
        toy_runner({**ic_sources, "atmos": Fill(ATMOS_GRID, {"z1000": 3.0})}), 96
    )
    for name in reference:
        assert series(streams[name]) == series(reference[name])
    assert atmos.ensembles == [[3]]
    assert ic_sources["ocean"].calls  # the ocean source is shared, read without members
    requests = runner.data_requests(item)
    assert [None if r.member is None else list(r.member) for r in requests] == [
        [3],
        None,
    ]


def test_batched_members_match_single_member_runs(
    ic_sources: Mapping[str, Fill],
) -> None:
    atmos = _MemberFill(ATMOS_GRID, {"z1000": 0.0, "sst": 2.0})
    runner = _toy({**ic_sources, "atmos": atmos}, source_member=lambda m: m // 2)
    assert runner.supports_member_batching
    final = np.timedelta64(96, "h")
    batched = list(runner.run_item(WorkItem(T0, final, member_ids=(2, 3, 4))))
    # Members 2 and 3 share source member 1, fetched once.
    assert atmos.ensembles == [[1, 2]]
    for member in (2, 3, 4):
        single = list(runner.run_item(WorkItem(T0, final, member_ids=(member,))))
        assert len(batched) == len(single)
        for many, one in zip(batched, single):
            assert many.keys() == one.keys()
            for name, x in many.items():
                assert x.dims[0] == "ensemble"
                xr.testing.assert_allclose(x.sel(ensemble=member, drop=True), one[name])


def test_perturbation_draws_each_member_alone(ic_sources: Mapping[str, Fill]) -> None:
    runner = _toy(ic_sources, perturbation={"ocean": Gaussian()})
    final = np.timedelta64(96, "h")
    batched = list(runner.run_item(WorkItem(T0, final, member_ids=(2, 3))))
    initial = next(step["ocean"] for step in batched if "ocean" in step)
    assert not np.allclose(initial.sel(ensemble=2), initial.sel(ensemble=3))
    assert not np.allclose(initial, 2.0)
    for member in (2, 3):
        single = list(runner.run_item(WorkItem(T0, final, member_ids=(member,))))
        for many, one in zip(batched, single):
            for name, x in many.items():
                xr.testing.assert_allclose(x.sel(ensemble=member, drop=True), one[name])


@pytest.mark.parametrize(
    "perturbation, match",
    [
        ({"sea": Gaussian()}, "unknown component 'sea'"),
        ({"double": Gaussian()}, "no initial condition"),
        ({"atmos": BredVector(lambda x: x)}, "not supported by the runners"),
    ],
)
def test_perturbation_needs_a_stateful_component(
    ic_sources: Mapping[str, Fill], perturbation: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        CoupledRunner(
            {"atmos": atmosphere(), "double": Double()},
            [Connector("atmos", "double")],
            sources={"atmos": (ic_sources["atmos"], Fill(ATMOS_GRID, {"sst": 2.0}))},
            perturbation=perturbation,
        )
