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

from collections import OrderedDict
from dataclasses import make_dataclass
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

try:
    from weathernext.utils import fiddle_config_io
    from weathernext.weathernext2 import fgn
except ImportError:
    fiddle_config_io = fgn = None

from test_graphcast import (
    _check_device_selector,
    _input,
    _offline_backend,
    _prediction,
    _require_device,
)

import earth2studio.models.px.weathernext2_cyclones as module
from earth2studio.data import Random, fetch_data
from earth2studio.models.conformance import check_prognostic_contract
from earth2studio.models.px.graphcast_operational import _add_tisr_batched
from earth2studio.models.px.weathernext2_cyclones import (
    WeatherNext2,
    WeatherNext2Cyclones,
    WeatherNext2CyclonesMini,
    _add_e2s_cyclone_columns,
)
from earth2studio.utils.coords import coord_array_like

TEST_TIME = np.array([np.datetime64("2025-01-01T00:00")])


@pytest.fixture(params=[WeatherNext2CyclonesMini, WeatherNext2Cyclones, WeatherNext2])
def mock_weathernext2_model(request, monkeypatch):
    if module.jax is not None:
        ckpt = fgn.CheckPoint(params={}, description="test", license="test")
        grid = np.ones((9, 12), dtype=np.float32)
        p = request.param(ckpt, grid, grid, jit_compile=False)
    else:
        _offline_backend(monkeypatch, module)
        monkeypatch.setattr(module, "pd", pd)
        p = request.param.__new__(request.param)
        torch.nn.Module.__init__(p)
        p.register_buffer("device_buffer", torch.empty(0))
        p.land_sea_mask = np.ones((9, 12), dtype=np.float32)
        p.geopotential_at_surface = p.land_sea_mask.copy()
        p.task_config = make_dataclass(
            "Task", [("target_variables", tuple), ("forcing_variables", tuple)]
        )((), ("year_progress_sin", "toa_incident_solar_radiation"))
        p.track_cyclones = False
        p._cyclone_tracker = None
        p._reset_cyclone_tracks()
        p.prng_key = None

    def prediction(**kwargs):
        noise = (
            float(module.jax.random.uniform(kwargs["rng"])) / 100
            if module.hk is not None
            else float(np.random.default_rng(np.asarray(kwargs["rng"])).random()) / 100
        )
        return _prediction(**kwargs) + noise

    p.run_forward = prediction
    _check_device_selector(monkeypatch, p)
    return p


def fetch_random_input(model, time=TEST_TIME, device="cpu"):
    return _input(model, time, device)


def assert_output(out, model, time=TEST_TIME):
    assert out.shape == (len(time), 1, len(model.OUTPUT_VARIABLES), 9, 12)
    assert list(out.dims) == ["time", "lead_time", "variable", "lat", "lon"]
    assert np.array_equal(out.coords["variable"], model.OUTPUT_VARIABLES)
    assert np.array_equal(out.time, time)


@pytest.mark.parametrize(
    "time,device",
    [
        (TEST_TIME, "cpu"),
        (
            np.array(
                [
                    np.datetime64("2025-01-01T00:00"),
                    np.datetime64("2025-01-02T00:00"),
                ]
            ),
            "cuda:0",
        ),
    ],
)
def test_weathernext2_call(time, device, mock_weathernext2_model):
    _require_device(module, device)
    model = mock_weathernext2_model.to(device)
    x = fetch_random_input(model, time)
    out = model(x)
    assert_output(out, model, time)
    assert out.name == x.name and out.encoding == x.encoding and out.marker == 7


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_weathernext2_iter(device, mock_weathernext2_model):
    _require_device(module, device)
    model = mock_weathernext2_model.to(device)
    x = fetch_random_input(model).expand_dims(member=2)
    saved = x.copy(deep=True)
    calls = []

    def hook(field):
        assert field.dims == x.dims and "member" not in field.coords
        calls.append(field.sizes["lead_time"])
        field.data += 1
        return field

    model.front_hook = model.rear_hook = hook
    iterator = model.create_iterator(x)
    first = next(iterator)
    before = first.copy(deep=True)
    second = next(iterator)
    assert calls == [1, 1, 1]
    assert second.lead_time.values == np.timedelta64(12, "h")
    delta = (
        second.sel(variable="t2m").e2s.to_torch()[0]
        - first.sel(variable="t2m").e2s.to_torch()[0]
    )
    assert torch.all((delta >= 2) & (delta < 2.021))
    xr.testing.assert_identical(x, saved)
    before.data += 1
    xr.testing.assert_identical(first, before)
    model.clear_hooks()
    iterator = model.create_iterator(x)
    next(iterator)
    assert next(iterator).lead_time.values == np.timedelta64(12, "h")


def test_weathernext2_concurrent_iterators(mock_weathernext2_model):
    x = fetch_random_input(mock_weathernext2_model)
    first = mock_weathernext2_model.create_iterator(x)
    other = x.copy(deep=True)
    other.data += 1
    second = mock_weathernext2_model.create_iterator(other)
    next(first), next(second)
    assert not next(first).equals(next(second))


def test_weathernext2_rng_advances(monkeypatch, mock_weathernext2_model):
    mock_weathernext2_model.set_rng(0)
    rngs = []

    def record_rng(*args, rng, targets_template, **kwargs):
        rngs.append(np.asarray(rng))
        return targets_template

    monkeypatch.setattr(mock_weathernext2_model, "run_forward", record_rng)
    x = fetch_random_input(mock_weathernext2_model)
    mock_weathernext2_model(x)
    mock_weathernext2_model(x)
    assert len(rngs) == 2 and not np.array_equal(*rngs)
    key = np.asarray(mock_weathernext2_model.prng_key).copy()
    iterator = mock_weathernext2_model.create_iterator(x)
    next(iterator)
    expected, _ = module.jax.random.split(key)
    np.testing.assert_array_equal(mock_weathernext2_model.prng_key, expected)
    iterator.close()


def test_weathernext2_conformance(mock_weathernext2_model):
    model = mock_weathernext2_model
    check_prognostic_contract(model)


def test_weathernext2_set_rng(mock_weathernext2_model):
    mock_weathernext2_model.set_rng(123)
    key = np.asarray(mock_weathernext2_model.prng_key)
    mock_weathernext2_model.set_rng(456, reset=False)
    np.testing.assert_array_equal(key, mock_weathernext2_model.prng_key)
    mock_weathernext2_model.set_rng(456)
    assert not np.array_equal(key, mock_weathernext2_model.prng_key)
    mock_weathernext2_model.set_rng(123)
    np.testing.assert_array_equal(key, mock_weathernext2_model.prng_key)


@pytest.mark.parametrize("cls", [WeatherNext2CyclonesMini, WeatherNext2])
def test_weathernext2_target_order(cls):
    pytest.importorskip("weathernext")
    task = fiddle_config_io.get_fiddle_config_by_name(
        f"weathernext2/configs/{cls.MODEL_NAME}"
    ).task
    expected = tuple(
        variable
        for variable in task.target_variables
        if not variable.startswith("cyclone")
    )
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.track_cyclones = False
    assert model._load_task_config().target_variables == expected
    static = {"land_sea_mask", "geopotential_at_surface", *task.forcing_variables}
    assert set(module._target_variables(cls.INPUT_VARIABLES)) == (
        set(task.input_variables) - static
    )


def test_weathernext2_cyclone_tracks_inactive(mock_weathernext2_model):
    with mock.patch(
        "earth2studio.models.px.weathernext2_cyclones.logger.warning"
    ) as warning:
        assert mock_weathernext2_model.cyclone_tracks.empty
    warning.assert_called_once()


def test_weathernext2_cyclone_track_aliases():
    tracks = _add_e2s_cyclone_columns(
        pd.DataFrame(
            {
                "minimum_sea_level_pressure_hpa": [990.0],
                "maximum_sustained_wind_speed_knots": [20.0],
            }
        )
    )
    np.testing.assert_allclose(tracks[["tcmsl", "tcw10m"]], [[99000.0, 10.28888]])


def test_weathernext2_call_records_cyclone_fields(mock_weathernext2_model):
    model = mock_weathernext2_model
    model.track_cyclones = True
    x = fetch_random_input(model)
    with (
        mock.patch.object(model, "_reset_cyclone_tracks") as reset,
        mock.patch.object(model, "_record_cyclone_fields") as record,
    ):
        model(x)
    reset.assert_called_once_with()
    record.assert_called_once()


TRACK_TIMES = np.array(["2025-01-01T00:00", "2025-01-02T00:00"], dtype="datetime64[ns]")


def _track_cyclones(model, monkeypatch):
    """Switch tracking on, with a tracker that finds one point per lead time.

    Returns the forecasts the tracker was called on, as (initial time, lead hours).
    """
    calls = []

    def tracker(fields, initial_storms_df):
        hours = (fields.time.values / np.timedelta64(1, "h")).astype(int)
        calls.append((fields.init_time.values[()], hours.tolist()))
        return pd.DataFrame(
            {
                "init_time": fields.init_time.values[()],
                "lead_hours": hours,
                "minimum_sea_level_pressure_hpa": 990.0,
                "maximum_sustained_wind_speed_knots": 20.0,
            }
        )

    model.track_cyclones = True
    model._cyclone_tracker = tracker
    monkeypatch.setattr(model, "_empty_initial_storms", pd.DataFrame)

    def prediction(**kwargs):
        result = _prediction(**kwargs)
        return result.assign(cyclone_field=xr.zeros_like(result["2m_temperature"]))

    model.run_forward = prediction
    return calls


def _record_step(model, lead_hours, time=TRACK_TIMES[0]):
    """Record the cyclone fields of one predicted step"""
    field = (("batch", "time", "lat", "lon"), np.ones((1, 1, 9, 12)))
    model._record_cyclone_fields(
        xr.Dataset({"cyclone_field": field, "2m_temperature": field}),
        OrderedDict(
            time=np.array([time]),
            lead_time=np.array([np.timedelta64(lead_hours, "h")]),
        ),
    )


def test_weathernext2_cyclones_tracked_when_read(monkeypatch, mock_weathernext2_model):
    model = mock_weathernext2_model
    calls = _track_cyclones(model, monkeypatch)
    assert model.cyclone_tracks.empty
    # Steps arrive in any order: the tracker gets them sorted by lead time
    for lead_hours in (6, 18, 12):
        _record_step(model, lead_hours)
    assert not calls

    tracks = model.cyclone_tracks
    assert calls == [(TRACK_TIMES[0], [6, 12, 18])]
    assert tracks["lead_hours"].tolist() == [6, 12, 18]
    np.testing.assert_allclose(tracks["tcmsl"], 99000.0)

    # Unchanged steps are not tracked again, and the caller owns its copy
    tracks["tcmsl"] = 0.0
    np.testing.assert_allclose(model.cyclone_tracks["tcmsl"], 99000.0)
    assert len(calls) == 1

    _record_step(model, 24)
    assert len(model.cyclone_tracks) == 4 and len(calls) == 2

    model._reset_cyclone_tracks()
    assert model.cyclone_tracks.empty and len(calls) == 2


def test_weathernext2_cyclones_tracked_per_forecast(
    monkeypatch, mock_weathernext2_model
):
    model = mock_weathernext2_model
    calls = _track_cyclones(model, monkeypatch)
    for lead_hours in (6, 12):
        for time in TRACK_TIMES:
            _record_step(model, lead_hours, time)

    tracks = model.cyclone_tracks
    assert calls == [(time, [6, 12]) for time in TRACK_TIMES]
    assert tracks["init_time"].tolist() == list(np.repeat(TRACK_TIMES, 2))
    assert tracks.index.tolist() == [0, 1, 2, 3]


def test_weathernext2_cyclone_tracks_skip_trackless_forecasts(
    monkeypatch, mock_weathernext2_model
):
    model = mock_weathernext2_model
    _track_cyclones(model, monkeypatch)
    tracker = model._cyclone_tracker

    def no_tracks_in_first_forecast(fields, initial_storms_df):
        tracks = tracker(fields, initial_storms_df)
        return tracks if fields.init_time.values[()] == TRACK_TIMES[1] else tracks[:0]

    model._cyclone_tracker = no_tracks_in_first_forecast
    _record_step(model, 6)
    assert model.cyclone_tracks.empty
    assert "lead_hours" in model.cyclone_tracks.columns
    _record_step(model, 6, TRACK_TIMES[1])
    assert model.cyclone_tracks["init_time"].tolist() == [TRACK_TIMES[1]]


def test_weathernext2_rollout_tracks_cyclones_once(
    monkeypatch, mock_weathernext2_model
):
    model = mock_weathernext2_model
    calls = _track_cyclones(model, monkeypatch)
    iterator = model.create_iterator(fetch_random_input(model, TRACK_TIMES))
    for _ in range(3):
        next(iterator)
    assert not calls
    assert len(model.cyclone_tracks) == 6
    assert calls == [(time, [6, 12, 18]) for time in TRACK_TIMES]


def test_weathernext2_cyclone_tracks_follow_state(monkeypatch, mock_weathernext2_model):
    # Tracks belong to the steps of the state the model was advanced from last
    model = mock_weathernext2_model
    calls = _track_cyclones(model, monkeypatch)
    first, state = model.initialize(fetch_random_input(model))
    second, later = model.step(first, state)
    assert model.cyclone_tracks["lead_hours"].tolist() == [6, 12]

    # Another forecast leaves the fields of a state as they were
    model.initialize(fetch_random_input(model, TRACK_TIMES[1:]))
    assert model.cyclone_tracks["lead_hours"].tolist() == [6]
    model.step(second, later)
    assert model.cyclone_tracks["lead_hours"].tolist() == [6, 12, 18]
    assert model.cyclone_tracks["init_time"].nunique() == 1
    assert [hours for _, hours in calls] == [[6, 12], [6], [6, 12, 18]]


@pytest.mark.parametrize(
    "coords,device",
    [
        (OrderedDict(lat=np.random.randn(9)), "cpu"),
        (OrderedDict(lat=np.random.randn(9), phoo=np.random.randn(12)), "cuda:0"),
    ],
)
def test_weathernext2_exceptions(coords, device, mock_weathernext2_model):
    model = mock_weathernext2_model.to(device)
    x = fetch_data(
        Random(coords),
        TEST_TIME,
        model.input_coords()["variable"],
        model.input_coords()["lead_time"],
        device=device,
    )
    with pytest.raises((KeyError, ValueError)):
        model(x)


def test_weathernext2_operational_checkpoint():
    assert WeatherNext2Cyclones._params_path(1).endswith(
        "/WeatherNextCyclones_<2025_model1.npz"
    )
    assert WeatherNext2._params_path(4).endswith("/WeatherNext2_<2025_model4.npz")
    with pytest.raises(ValueError, match="1 through 4"):
        WeatherNext2._params_path(0)
    for cls, n_input in (
        (WeatherNext2Cyclones, 83),
        (WeatherNext2CyclonesMini, 83),
        (WeatherNext2, 85),
    ):
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        shape = (181, 360) if cls is WeatherNext2CyclonesMini else (721, 1440)
        model.land_sea_mask = np.ones(shape)
        signature = model.input_coords()
        assert signature.shape == (0, 0, 2, n_input, *shape)
        assert signature.attrs["type"] == "LatLonGrid"
        assert signature.attrs["dims"] == ["lat", "lon"]
        assert signature.attrs["shape"] == list(shape)
        assert signature.attrs["topology"] == "rectilinear"
        assert signature.attrs["crs"] == "EPSG:4326"
        np.testing.assert_array_equal(signature.lat, np.linspace(90, -90, shape[0]))
        np.testing.assert_array_equal(
            signature.lon, np.linspace(0, 360, shape[1], endpoint=False)
        )
        output = model.output_coords(signature).coords["variable"]
        assert "tp06" in output and len(output) == n_input + 1
        assert ("u100m" in output) == (cls is WeatherNext2)


@pytest.mark.package
@pytest.mark.parametrize("cls", [WeatherNext2Cyclones, WeatherNext2])
def test_weathernext2_operational_package(cls):
    pytest.importorskip("weathernext")
    model = cls.load_model(cls.load_default_package(), jit_compile=False)
    assert tuple(len(model.input_coords()[dim]) for dim in ("lat", "lon")) == (
        721,
        1440,
    )


@pytest.mark.package
def test_weathernext2_package():
    pytest.importorskip("weathernext")
    torch.cuda.empty_cache()
    model = WeatherNext2CyclonesMini.load_model(
        WeatherNext2CyclonesMini.load_default_package(), jit_compile=False
    ).to("cuda:0")
    assert (
        len(model.input_coords()["lat"]),
        len(model.input_coords()["lon"]),
        len(model.output_coords(model.input_coords())["variable"]),
    ) == (181, 360, 84)


@pytest.mark.parametrize("n_batch", [1, 4])
def test_weathernext2_tisr_batched(n_batch):
    """TISR is broadcast across members and matches the single-member value."""
    import xarray as xr

    data_utils = pytest.importorskip("weathernext.utils.data_utils")

    lat = np.linspace(-90.0, 90.0, 9)
    lon = np.linspace(0.0, 330.0, 12)
    start = np.datetime64("2025-01-01T00:00")
    stamps = np.array([start, start + np.timedelta64(6, "h")])

    def make(n):
        return xr.Dataset(
            {
                "x": (
                    ("batch", "time", "lat", "lon"),
                    np.zeros((n, 2, lat.size, lon.size), dtype=np.float32),
                )
            },
            coords={
                "batch": np.arange(n),
                "time": np.array([np.timedelta64(0, "h"), np.timedelta64(6, "h")]),
                "lat": lat,
                "lon": lon,
                "datetime": (("batch", "time"), np.tile(stamps, (n, 1))),
            },
        )

    tisr = getattr(data_utils, "TISR", "toa_incident_solar_radiation")
    reference = make(1)
    data_utils.add_tisr_var(reference)
    expected = reference[tisr].isel(batch=0).values

    data = make(n_batch)
    _add_tisr_batched(data, data_utils)

    assert data.sizes["batch"] == n_batch
    for member in range(n_batch):
        np.testing.assert_allclose(data[tisr].isel(batch=member).values, expected)


@pytest.mark.parametrize("n_batch", [1, 4])
def test_weathernext2_from_dataarray_batched(n_batch, mock_weathernext2_model):
    """Converted datasets keep the caller's batch width on data and datetime."""
    import xarray as xr

    model = mock_weathernext2_model
    coords = coord_array_like(
        model.input_coords(), {"batch": np.arange(n_batch), "time": TEST_TIME}
    )
    data = xr.DataArray(
        torch.randn(coords.shape, dtype=torch.float32).numpy(),
        dims=coords.dims,
        coords=coords.coords,
    )

    out, _ = model.from_dataarray_to_dataset(data, 6)

    assert out.sizes["batch"] == n_batch
    assert out["datetime"].sizes["batch"] == n_batch
    batched = [n for n in out.data_vars if "batch" in out[n].dims]
    assert batched, "no data variable carried a batch dimension"
    for name in batched:
        assert out[name].sizes["batch"] == n_batch, name
    # Static fields are shared across members and stay unbatched.
    assert "batch" not in out["land_sea_mask"].dims
