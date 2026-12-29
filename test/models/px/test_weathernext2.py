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

import dataclasses
import functools
import importlib
import subprocess
import sys
from collections import OrderedDict
from dataclasses import make_dataclass
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

try:
    import haiku as hk
    import jax
    from weathernext.utils import (
        data_modalities,
        fiddle_config_io,
        mesh_transformer,
        sparse_transformer,
    )
    from weathernext.weathernext2 import fgn
except ImportError:
    hk = jax = data_modalities = mesh_transformer = sparse_transformer = None
    fiddle_config_io = fgn = None

from test_graphcast import (
    _check_device_selector,
    _input,
    _offline_backend,
    _prediction,
    _require_device,
)

import earth2studio.models.px.graphcast_operational as glue
import earth2studio.models.px.weathernext2_cyclones as module
from earth2studio.data import Random, fetch_data
from earth2studio.grids.base import E2S_CRS, E2S_GRID_ID
from earth2studio.models.conformance import check_prognostic_contract
from earth2studio.models.nn import weathernext2_fast as nn_fast
from earth2studio.models.px.graphcast_operational import _add_tisr_batched
from earth2studio.models.px.weathernext2_cyclones import (
    WeatherNext2,
    WeatherNext2Cyclones,
    WeatherNext2CyclonesMini,
    _add_e2s_cyclone_columns,
)
from earth2studio.utils import from_torch
from earth2studio.utils.coords import coord_array_like

TEST_TIME = np.array([np.datetime64("2025-01-01T00:00")])
WN2_MODELS = [WeatherNext2CyclonesMini, WeatherNext2Cyclones, WeatherNext2]


@pytest.fixture(params=WN2_MODELS)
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


TRACK_TIMES = np.array(["2025-01-01T00:00", "2025-01-02T00:00"], dtype="datetime64[ns]")


def _fake_tracker(model, monkeypatch):
    calls = []

    def tracker(fields, initial_storms_df):
        hours = (fields.time.values / np.timedelta64(1, "h")).astype(int)
        calls.append((fields.init_time.values[()], hours.tolist()))
        return pd.DataFrame(
            {
                "track_id": "0",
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


def test_weathernext2_cyclones_tracked_when_read(monkeypatch, mock_weathernext2_model):
    model = mock_weathernext2_model
    calls = _fake_tracker(model, monkeypatch)
    assert model.cyclone_tracks.empty
    x = fetch_random_input(model)
    iterator = model.create_iterator(x)
    for _ in range(3):
        next(iterator)
    assert not calls

    tracks = model.cyclone_tracks
    assert calls == [(TRACK_TIMES[0], [6, 12, 18])]
    assert tracks["lead_hours"].tolist() == [6, 12, 18]
    assert tracks["track_id"].tolist() == ["0"] * 3
    np.testing.assert_allclose(tracks["tcmsl"], 99000.0)

    # Unchanged steps are not tracked again, and the caller owns its copy
    tracks["tcmsl"] = 0.0
    np.testing.assert_allclose(model.cyclone_tracks["tcmsl"], 99000.0)
    assert len(calls) == 1

    next(iterator)
    assert len(model.cyclone_tracks) == 4 and len(calls) == 2

    model(x)
    assert len(calls) == 2
    assert model.cyclone_tracks["lead_hours"].tolist() == [6]
    assert len(calls) == 3


def test_weathernext2_cyclone_tracks_skip_trackless_forecasts(
    monkeypatch, mock_weathernext2_model
):
    model = mock_weathernext2_model
    _fake_tracker(model, monkeypatch)
    tracker = model._cyclone_tracker

    def no_tracks_in_first_forecast(fields, initial_storms_df):
        tracks = tracker(fields, initial_storms_df)
        return tracks if fields.init_time.values[()] == TRACK_TIMES[1] else tracks[:0]

    model._cyclone_tracker = no_tracks_in_first_forecast
    model(fetch_random_input(model))
    assert model.cyclone_tracks.empty
    assert "lead_hours" in model.cyclone_tracks.columns
    model(fetch_random_input(model, TRACK_TIMES))
    assert model.cyclone_tracks["init_time"].tolist() == [TRACK_TIMES[1]]


def test_weathernext2_rollout_tracks_cyclones_once(
    monkeypatch, mock_weathernext2_model
):
    model = mock_weathernext2_model
    calls = _fake_tracker(model, monkeypatch)
    times = TRACK_TIMES[[0, 1, 0]]
    iterator = model.create_iterator(fetch_random_input(model, times))
    for _ in range(3):
        next(iterator)
    assert not calls
    tracks = model.cyclone_tracks
    assert calls == [(time, [6, 12, 18]) for time in times]
    assert tracks["init_time"].tolist() == list(np.repeat(times, 3))
    assert tracks.index.tolist() == list(range(9))
    assert tracks["track_id"].nunique() == 3
    assert (
        tracks.groupby("track_id")["lead_hours"].apply(list).tolist()
        == [[6, 12, 18]] * 3
    )


def test_weathernext2_cyclone_tracks_follow_state(monkeypatch, mock_weathernext2_model):
    # Tracks belong to the steps of the state the model was advanced from last
    model = mock_weathernext2_model
    calls = _fake_tracker(model, monkeypatch)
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


TIME = np.array([np.datetime64("2024-10-07T06:00")])
ON_GPU = jax is not None and jax.devices()[0].platform == "gpu"
# The test mesh has 162 nodes and the test grid 684 points: these sizes give
# several blocks everywhere, the last ones partly filled. The block-sparse
# attention is plain JAX, so that equality with upstream can be asserted.
SMALL = module.FastSettings(
    attention_block=16,
    attention_kernel=False,
    decoder_block=100,
    encoder_block=50,
    sender_block=200,
)
# upstream initialises these to zero, which would hide the attention
VISIBLE_ATTENTION = dict(attn_winit_final_mult=2.0, ffw_winit_final_mult=2.0)


def _mesh(splits):
    pytest.importorskip("weathernext")
    mesh = data_modalities.TriangularMeshData.with_icosahedral_mesh(
        data=None, splits_list=[2] * splits
    )
    adjacency = mesh_transformer._get_adjacency_matrix(mesh, add_self_edges=True)
    return adjacency, nn_fast.mesh_positions(mesh)


@pytest.fixture
def small_config(monkeypatch, tmp_path):
    pytest.importorskip("weathernext")
    load = fiddle_config_io.get_fiddle_config_by_name

    def small(name):
        config = load(name)
        kwargs = config.predictor_kwargs["noisy_function_kwargs"]
        kwargs["mesh_num_splits"] = 2
        transformer = kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]
        transformer.update(num_layers=2, attention_k_hop=2, **VISIBLE_ATTENTION)
        return config

    monkeypatch.setattr(module.fiddle_config_io, "get_fiddle_config_by_name", small)
    # select upstream's GPU attention fallback, which also runs on CPU
    monkeypatch.setattr(module.jax, "default_backend", lambda: "gpu")
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))


GRID = np.random.default_rng(0).random((19, 36)).astype(np.float32)


def _checkpoint(params):
    return fgn.CheckPoint(params=params, description="test", license="test")


@functools.cache
def _upstream_params(cls, track_cyclones):
    reference = cls(_checkpoint({}), GRID, 2 * GRID, track_cyclones=track_cyclones)
    packed, _ = glue.batch_func()._compress_array(reference, _fast_input(reference))
    _, inputs, targets, forcings = glue._jax_inputs(
        reference, packed.isel(time=slice(0, 1)), 6, module.data_utils
    )
    return jax.jit(reference._transform().init)(
        jax.random.PRNGKey(0), inputs, targets * np.nan, forcings
    )


def _model(fast=False, cls=module.WeatherNext2CyclonesMini, **kwargs):
    params = _upstream_params(cls, kwargs.get("track_cyclones", False))
    model = cls(_checkpoint(params), GRID, 2 * GRID, fast=fast, **kwargs)
    model.set_rng(7)
    return model


def _fast_input(model, times=TIME, seed=0):
    signature = coord_array_like(model.input_coords(), {"time": times})
    signature = coord_array_like(signature, {"batch": [0]})
    values = torch.randn(signature.shape, generator=torch.Generator().manual_seed(seed))
    return from_torch(values, signature).isel(batch=0, drop=True)


def _roll(model, x, n_steps):
    y, state = model.initialize(x)
    forecasts = [y]
    for _ in range(n_steps):
        y, state = model.step(y, state)
        forecasts.append(y)
    return forecasts, state


def _assert_close(got, expected, tolerance):
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=tolerance * np.abs(expected).max()
    )


# ---- optional dependency -----------------------------------------------------
@pytest.mark.slow
def test_import_without_weathernext():
    code = (
        "import sys; sys.modules['haiku'] = sys.modules['scipy'] = None; "
        "import earth2studio.models.px; "
        "from earth2studio.models.nn import weathernext2_fast as m; "
        "assert m.hk is None"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_upstream_private_names_exist():
    pytest.importorskip("weathernext")
    for module_name, name in nn_fast._UPSTREAM_PRIVATE:
        upstream = importlib.import_module(f"weathernext.utils.{module_name}")
        assert hasattr(upstream, name), f"weathernext.utils.{module_name}.{name}"
    gnn = nn_fast._PointsMeshGNN
    assert callable(gnn._get_edge_indices)


# ---- node order and attention plans ----------------------------------------
@pytest.mark.parametrize("n,block_size", [(100, 16), (257, 64), (64, 64), (10, 16)])
def test_compact_blocks(n, block_size):
    positions = np.random.default_rng(0).standard_normal((n, 3))
    order = nn_fast.compact_blocks(positions, block_size)
    assert sorted(order.tolist()) == list(range(n))
    # the first split separates the points along their widest coordinate
    if n > 2 * block_size:
        axis = np.argmax(np.ptp(positions, axis=0))
        half = (-(-n // block_size) // 2) * block_size
        assert (
            positions[order[:half], axis].max() <= positions[order[half:], axis].min()
        )


def _mask_of_block_plan(plan, n, block_size):
    allowed = np.unpackbits(
        plan["mask_bits"], axis=-1, count=plan["keys"].shape[1]
    ).astype(bool)
    mask = np.zeros((len(allowed) * block_size, n), dtype=bool)
    for i, (keys, rows) in enumerate(zip(plan["keys"], allowed)):
        for q, row in enumerate(rows):
            mask[i * block_size + q, keys[row]] = True
    return mask


def _mask_of_tile_plan(plan, n, tile_queries):
    n_tiles = len(plan["tiles"])
    mask = np.zeros((n_tiles * tile_queries, -(-n // 32) * 32), dtype=bool)
    for i, (tiles, words) in enumerate(zip(plan["tiles"], plan["mask_words"])):
        count = plan["counts"][i, 0]
        assert not words[count:].any()
        for tile, word in zip(tiles[:count], words):
            bits = (word[:, None] >> np.arange(32, dtype=np.uint32)) & 1
            rows = slice(i * tile_queries, (i + 1) * tile_queries)
            mask[rows, tile * 32 : (tile + 1) * 32] = bits.astype(bool)
    return mask


@pytest.mark.parametrize(
    "build,rebuild",
    [
        (nn_fast.block_attention_plan, _mask_of_block_plan),
        (nn_fast.tile_attention_plan, _mask_of_tile_plan),
    ],
)
def test_attention_plan_covers_mask(build, rebuild):
    adjacency, positions = _mesh(3)
    expected = (adjacency**3).toarray().astype(bool)
    n, block_size = len(expected), 64
    plan = build(adjacency, 3, positions, block_size)
    order = plan["order"]
    np.testing.assert_array_equal(plan["inverse"][order], np.arange(n))
    mask = rebuild(plan, n, block_size)
    np.testing.assert_array_equal(mask[:n, :n], expected[order][:, order])
    assert not mask[:n, n:].any()
    # padded queries attend to exactly one key, which keeps their softmax finite
    assert (mask[n:].sum(axis=1) == 1).all()


def test_cached_plan(tmp_path):
    adjacency, positions = _mesh(2)
    args = (nn_fast.block_attention_plan, adjacency, 2, positions, 16)
    direct = nn_fast.block_attention_plan(*args[1:])
    built = nn_fast.cached_plan(*args, cache_dir=str(tmp_path))
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    loaded = nn_fast.cached_plan(*args, cache_dir=str(tmp_path))
    for plan in (built, loaded):
        assert set(plan) == set(direct)
        for name in direct:
            np.testing.assert_array_equal(plan[name], direct[name])
    # other settings and the other kind of plan do not reuse the stored plan
    nn_fast.cached_plan(
        nn_fast.block_attention_plan, adjacency, 2, positions, 32, str(tmp_path)
    )
    nn_fast.cached_plan(
        nn_fast.tile_attention_plan, adjacency, 2, positions, 16, str(tmp_path)
    )
    assert len(list(tmp_path.iterdir())) == 3
    # a damaged or truncated file is rebuilt
    stored = files[0].read_bytes()
    for damaged in (b"not a plan", stored[: len(stored) // 2]):
        files[0].write_bytes(damaged)
        again = nn_fast.cached_plan(*args, cache_dir=str(tmp_path))
        np.testing.assert_array_equal(again["order"], direct["order"])
        assert len(files[0].read_bytes()) == len(stored)
    # without a directory nothing is read or written
    nn_fast.cached_plan(nn_fast.block_attention_plan, adjacency, 2, positions, 8)
    assert len(list(tmp_path.iterdir())) == 3


# ---- mesh attention ---------------------------------------------------------
@pytest.mark.parametrize(
    "attention,settings",
    [
        (nn_fast.BlockSparseAttention, {}),
        (nn_fast.FusedTileAttention, {"products": "tf32"}),
    ],
)
@pytest.mark.parametrize("splits,k_hop,queries", [(2, 2, 16), (3, 3, 64), (2, 1, 256)])
def test_fast_transformer_matches_upstream(attention, settings, splits, k_hop, queries):
    adjacency, positions = _mesh(splits)
    n = adjacency.shape[0]
    kwargs = dict(
        attention_k_hop=k_hop,
        mask_type="full",
        num_heads=4,
        d_model=32,
        num_layers=2,
        ffw_hidden=64,
        **VISIBLE_ATTENTION,
    )

    def upstream(attention_type):
        return hk.transform(
            lambda x, c: sparse_transformer.Transformer(
                adj_mat=adjacency, attention_type=attention_type, **kwargs
            )(x, global_norm_conditioning=c)
        )

    new = hk.transform(
        lambda x, c: nn_fast.FastTransformer(
            adj_mat=adjacency,
            positions=positions,
            # the arithmetic of XLA, so that the tolerance is that of rounding
            attention=functools.partial(attention, queries=queries, **settings),
            **kwargs,
        )(x, global_norm_conditioning=c)
    )
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, n, 32)).astype(np.float32)
    c = rng.standard_normal((2, 8)).astype(np.float32)
    key = jax.random.PRNGKey(0)
    params = upstream("mha").init(key, x, c)

    # same parameter names and shapes, so upstream checkpoints load unchanged
    new_params = new.init(key, x, c)
    assert jax.tree_util.tree_structure(params) == jax.tree_util.tree_structure(
        new_params
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(new_params)
    ):
        assert a.shape == b.shape

    out = np.asarray(new.apply(params, None, x, c))
    for attention_type in ("mha", "triblockdiag_mha"):
        ref = np.asarray(upstream(attention_type).apply(params, None, x, c))
        _assert_close(out, ref, 5e-3 if ON_GPU else 2e-5)


def test_kernel_products():
    adjacency, positions = _mesh(3)
    n = adjacency.shape[0]
    rng = np.random.default_rng(0)
    q = rng.standard_normal((1, n, 2, 16)).astype(np.float32) / 4
    k = rng.standard_normal((1, n, 2, 16)).astype(np.float32)
    v = rng.standard_normal((1, n, 2, 32)).astype(np.float32)
    kernel = functools.partial(nn_fast.FusedTileAttention, adjacency, 3, positions)
    ref = np.asarray(kernel(products="tf32")(q, k, v))
    out = np.asarray(kernel(products="float16")(q, k, v))
    assert out.shape == (1, n, 2, 32) and out.dtype == np.float32
    _assert_close(out, ref, 5e-3)
    assert not np.array_equal(out, ref)


def test_kernel_arguments_are_checked():
    adjacency, positions = _mesh(2)
    with pytest.raises(ValueError, match="Unknown arithmetic"):
        nn_fast.FusedTileAttention(adjacency, 2, positions, products="float8")
    # the compiled kernel cannot work on sizes that are not powers of two
    compiled = nn_fast.FusedTileAttention(adjacency, 2, positions, interpret=False)
    q = np.zeros((1, adjacency.shape[0], 2, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="powers of two"):
        compiled(q, q, q[..., :12])


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"sender_block": 0}, "positive"),
        ({"kernel_products": "bfloat16"}, "Unknown kernel_products"),
        ({"attention_kernel": "triton"}, "Unknown attention_kernel"),
        ({"decoder_block": 1e5}, "integer"),
        ({"decoder_block": -1}, "negative"),
    ],
)
def test_settings_are_checked(settings, match):
    with pytest.raises(ValueError, match=match):
        module.FastSettings(**settings)


# ---- model: inputs, steps, state --------------------------------------------
@pytest.mark.parametrize("cls", [module.WeatherNext2CyclonesMini, module.WeatherNext2])
def test_fast_inputs_match_default(cls, small_config):
    model = _model(SMALL, cls, track_cyclones=True)
    packed, _ = glue.batch_func()._compress_array(model, _fast_input(model))
    _, *expected = glue._jax_inputs(
        model, packed.isel(time=slice(0, 1)), 6, module.data_utils
    )
    captured = []

    def capture(params, rng, inputs, targets, forcings):
        captured.extend((inputs, targets, forcings))
        raise StopIteration

    tensor, _ = packed.e2s.to_torch()
    progress = model._fast_progress(
        packed.time.values[0] + packed.lead_time.values[-1], 1
    )
    with pytest.raises(StopIteration):
        model._fast_apply(
            capture, None, None, jax.numpy.asarray(tensor[:, 0]), *progress
        )

    for got, ref in zip(captured, expected):
        assert list(got.data_vars) == list(ref.data_vars)
        assert set(got.coords) == set(ref.coords)
        for name in ref.coords:
            assert got.coords[name].dims == ref.coords[name].dims
            assert got.coords[name].dtype == ref.coords[name].dtype
            np.testing.assert_array_equal(got.coords[name], ref.coords[name])
        for name in ref.data_vars:
            assert got[name].dims == ref[name].dims
            assert got[name].dtype == ref[name].dtype
            np.testing.assert_array_equal(np.asarray(got[name].data), ref[name].values)


def _assert_same_forecasts(expected, forecasts, tolerance):
    for a, b in zip(expected, forecasts, strict=True):
        assert a.dims == b.dims and a.dtype == b.dtype
        for name in a.coords:
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        _assert_close(b.values, a.values, tolerance)
    # the forecast changes from step to step, so the agreement is not trivial
    assert not np.array_equal(expected[0].values, expected[1].values)


@pytest.mark.slow
@pytest.mark.parametrize("track_cyclones", [False, True])
def test_fast_step_matches_default(track_cyclones, small_config, monkeypatch):
    tracked = {False: [], True: []}
    update = module._WeatherNext2Base._record_cyclone_fields

    def record(self, predictions, *args, **kwargs):
        if self.track_cyclones:
            tracked[self.fast].append(predictions)
        return update(self, predictions, *args, **kwargs)

    monkeypatch.setattr(module._WeatherNext2Base, "_record_cyclone_fields", record)
    runs = []
    for fast in (False, SMALL):
        model = _model(fast, track_cyclones=track_cyclones)
        forecasts, state = _roll(model, _fast_input(model), 2)
        runs.append(forecasts)
        assert len(state["cyclone_fields"]) == (3 if track_cyclones else 0)
        if track_cyclones:
            assert [
                field.forecast_index.item() for field in state["cyclone_fields"]
            ] == [0, 0, 0]
    _assert_same_forecasts(*runs, 2e-5)
    # the direct step would drop the cyclone fields: it is off while tracking
    assert (state["direct"] is None) == track_cyclones

    # The tracker receives the same cyclone fields on both paths (the default
    # path passes them within the whole prediction).
    assert len(tracked[False]) == len(tracked[True]) == (3 if track_cyclones else 0)
    for a, b in zip(tracked[False], tracked[True]):
        assert len(b.data_vars) > 0
        for name, field in b.data_vars.items():
            expected = a[name].transpose(*field.dims).values
            _assert_close(field.values, expected, 2e-5)
            assert expected.any()


@pytest.mark.slow
@pytest.mark.parametrize("cls", WN2_MODELS)
@pytest.mark.parametrize("track_cyclones", [False, True])
def test_default_cuda_rollout_keeps_fields_on_device(
    cls, track_cyclones, small_config, monkeypatch
):
    _require_device(module, "cuda:0")
    model = _model(False, cls, track_cyclones=track_cyclones).cuda()
    x = _fast_input(model)
    if not track_cyclones:
        x = x.expand_dims(ensemble=[0, 1]).copy()

    def rollout():
        model.set_rng(7)
        y, state = model.initialize(x)
        z, state = model.step(y + 1, state)
        return [y, z, state["history"]], state

    with monkeypatch.context() as patch:
        patch.setattr(model, "run_forward", lambda **kwargs: None)
        assert model._device_forward(x) is None

    with monkeypatch.context() as patch:
        patch.setattr(model, "_device_forward", lambda x: None)
        expected, reference = rollout()
    _ = model._fast_layout

    def unexpected(*args, **kwargs):
        pytest.fail("Default GPU rollout rebuilt host inputs or enabled fast kernels")

    monkeypatch.setattr(glue, "_jax_inputs", unexpected)
    monkeypatch.setattr(model, "_fast_configure", unexpected)
    actual, state = rollout()

    def compare_fields(a, b):
        assert a.dims == b.dims and a.dtype == b.dtype
        xr.testing.assert_identical(a.coords.to_dataset(), b.coords.to_dataset())
        for lhs, rhs in zip(
            a.e2s.to_torch()[0].unbind(a.get_axis_num("variable")),
            b.e2s.to_torch()[0].unbind(b.get_axis_num("variable")),
            strict=True,
        ):
            _assert_close(rhs.cpu().numpy(), lhs.cpu().numpy(), 5e-3)

    for a, b in zip(expected, actual, strict=True):
        compare_fields(a, b)
    np.testing.assert_array_equal(state["keys"], reference["keys"])
    assert len(state["cyclone_fields"]) == (2 if track_cyclones else 0)
    for a, b in zip(reference["cyclone_fields"], state["cyclone_fields"], strict=True):
        assert a.data_vars.keys() == b.data_vars.keys()
        xr.testing.assert_equal(a.coords.to_dataset(), b.coords.to_dataset())
        for name in a.data_vars:
            _assert_close(b[name].values, a[name].transpose(*b[name].dims).values, 5e-3)

    calls = []

    def front(field):
        calls.append("front")
        return field + 1

    def rear(field):
        calls.append("rear")
        return field.copy()

    model.set_rng(7)
    model.front_hook = front
    model.rear_hook = rear
    iterator = model.create_iterator(x)
    for forecast in actual[:2]:
        compare_fields(forecast, next(iterator))
    assert calls == ["rear", "front", "rear"]


@pytest.mark.slow
def test_fast_step_with_times_and_ensemble_matches_default(small_config):
    times = TIME + np.array([0, 6], dtype="timedelta64[h]")
    runs = {}
    for name, fast in (("default", False), ("fast", SMALL)):
        model = _model(fast)
        x = _fast_input(model, times)
        # two initial times take the direct step with two keys
        runs[name, "times"], state = _roll(model, x, 2)
        assert (state["history"] is None) == bool(fast) and len(state["keys"]) == 2
        model.set_rng(7)
        members = x.expand_dims(ensemble=[0, 1]).copy()
        runs[name, "ensemble"] = _roll(model, members, 2)[0]
    for case in ("times", "ensemble"):
        _assert_same_forecasts(runs["default", case], runs["fast", case], 2e-5)


@pytest.mark.slow
@pytest.mark.parametrize(
    "settings,kwargs",
    [({"attention_block": 0}, {}), ({}, {"jit_compile": False})],
    ids=["upstream attention", "not compiled"],
)
def test_fast_variants_match_default(settings, kwargs, small_config):
    reference = _model(False)
    model = _model(dataclasses.replace(SMALL, **settings), **kwargs)
    expected, _ = _roll(reference, _fast_input(reference), 1)
    forecasts, _ = _roll(model, _fast_input(model), 1)
    _assert_same_forecasts(expected, forecasts, 2e-5)


@pytest.mark.slow
def test_fast_step_from_default_state(small_config):
    reference, model = _model(False), _model(SMALL)
    y, state = reference.initialize(_fast_input(reference))
    expected, _ = reference.step(y, state)
    forecast, _ = model.step(y, state)
    _assert_close(forecast.values, expected.values, 2e-5)


@pytest.mark.slow
def test_fast_direct_step_matches_general_route(small_config):
    runs = []
    for direct in (False, True):
        model = _model(dataclasses.replace(SMALL, direct_step=direct))
        x = _fast_input(model).assign_coords(marker=7).rename("weather")
        x.encoding["note"] = "kept"
        forecasts, state = _roll(model, x, 3)
        assert (state["history"] is None) == direct
        # a forecast on another grid is not advanced directly
        flipped = forecasts[-1].isel(lat=slice(None, None, -1))
        assert model._fast_direct_step(flipped, state) is None
        relabelled = forecasts[-1].copy()
        relabelled.attrs[E2S_GRID_ID] = "another grid"
        assert model._fast_direct_step(relabelled, state) is None
        # conflicting CRS metadata must be rejected by the public step
        for key in (E2S_CRS, "crs"):
            conflicting = forecasts[-1].copy()
            conflicting.attrs.pop(E2S_CRS, None)
            conflicting.attrs[key] = "EPSG:4807"
            assert model._fast_direct_step(conflicting, state) is None
            with pytest.raises(ValueError, match=E2S_CRS):
                model.step(conflicting, state)
        # an omitted default CRS is still accepted by shared validation
        implicit_crs = forecasts[-1].copy()
        implicit_crs.attrs.pop(E2S_CRS, None)
        expected, _ = model.step(forecasts[-1], state)
        actual, _ = model.step(implicit_crs, state)
        np.testing.assert_array_equal(actual.values, expected.values)
        # a caller-edited forecast (one variable removed) takes the general route
        y = forecasts[-1]
        edited = y.sel(variable=[v for v in y.coords["variable"].values if v != "tp06"])
        y, state = model.step(edited, state)
        assert state["history"] is not None
        forecasts.append(y)
        forecasts.append(model.step(y, state)[0])
        runs.append(forecasts)

    for a, b in zip(*runs, strict=True):
        assert a.dims == b.dims and a.name == b.name == "weather"
        assert a.encoding == b.encoding == {"note": "kept"}
        assert set(a.coords) == set(b.coords)
        for name in a.coords:
            assert a.coords[name].dims == b.coords[name].dims
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        np.testing.assert_array_equal(a.values, b.values)


@pytest.mark.slow
def test_fast_conformance(small_config):
    check_prognostic_contract(_model(SMALL))


# ---- encoder and decoder in blocks -------------------------------------------
@pytest.mark.slow
def test_blocked_points_mesh_gnn_matches_upstream(small_config, monkeypatch):
    blocked_call = nn_fast.BlockedPointsMeshGNN.__call__
    upstream_call = nn_fast._PointsMeshGNN.__call__
    compared = []

    def both(self, *args, **kwargs):
        blocked = blocked_call(self, *args, **kwargs)
        expected = upstream_call(self, *args, **kwargs)
        # the values exist only when the compiled step runs
        jax.debug.callback(
            lambda *arrays: compared.append([np.asarray(a) for a in arrays]),
            *(modality.data.main for modality in (*blocked, *expected)),
        )
        return blocked

    def unused(self, *args, **kwargs):
        raise AssertionError("the blocked network fell back to upstream's")

    model = _model(SMALL)
    monkeypatch.setattr(nn_fast.BlockedPointsMeshGNN, "__call__", both)
    monkeypatch.setattr(nn_fast._PointsMeshGNN, "__call__", unused)
    model.initialize(_fast_input(model))
    jax.effects_barrier()
    assert len(compared) == 2  # the encoder and the decoder
    for mesh, points, expected_mesh, expected_points in compared:
        assert mesh.shape[0] == 162 and points.shape[0] == 684
        _assert_close(mesh, expected_mesh, 2e-5)
        _assert_close(points, expected_points, 2e-5)
        assert not np.array_equal(mesh, points[:162])


# ---- kernel and precision in the model -------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize(
    "reduced_precision,settings,tolerance",
    [
        # the kernel with the arithmetic of XLA only reorders the sums
        (False, {"attention_kernel": "interpret", "kernel_products": "tf32"}, 2e-5),
        # the kernel as shipped: float16 products
        (False, {"attention_kernel": "interpret"}, 5e-3),
        (True, {"attention_kernel": "interpret"}, 5e-2),
        (True, {}, 5e-2),
    ],
)
def test_kernel_and_bfloat16_are_close_to_float32(
    reduced_precision, settings, tolerance, small_config
):
    reference = _model(SMALL)
    model = _model(
        dataclasses.replace(SMALL, **settings), reduced_precision=reduced_precision
    )
    expected, _ = _roll(reference, _fast_input(reference), 2)
    forecasts, _ = _roll(model, _fast_input(model), 2)
    _assert_same_forecasts(expected, forecasts, tolerance)
    assert not np.array_equal(expected[1].values, forecasts[1].values)


@pytest.mark.slow
@pytest.mark.parametrize("reduced_precision", [False, True])
def test_compiled_kernel_on_gpu(reduced_precision, small_config):
    _require_device(module, "cuda:0")
    runs = []
    for kernel in (False, True):
        settings = dataclasses.replace(SMALL, attention_kernel=kernel)
        model = _model(settings, reduced_precision=reduced_precision).to("cuda:0")
        forecasts, _ = _roll(model, _fast_input(model), 2)
        runs.append([y.e2s.to_torch()[0].cpu().numpy() for y in forecasts])
    for a, b in zip(*runs, strict=True):
        _assert_close(b, a, 5e-2 if reduced_precision else 5e-3)
    assert not np.array_equal(runs[0][1], runs[1][1])


@pytest.mark.slow
def test_model_follows_device(small_config):
    _require_device(module, "cuda:0")
    model = _model(SMALL)
    y, state = model.initialize(_fast_input(model))
    on_cpu = [y, model.step(y, state)[0]]
    model.to("cuda:0")
    # a state from before the move continues on the new device, directly
    moved, moved_state = model.step(y, state)
    assert moved_state["history"] is None
    _assert_close(moved.e2s.to_torch()[0].cpu().numpy(), on_cpu[1].values, 5e-3)
    # and a forecast started there
    model.set_rng(7)
    on_gpu, _ = _roll(model, _fast_input(model), 1)
    assert set(model._fast_steps) == {False, True}
    for a, b in zip(on_cpu, on_gpu, strict=True):
        _assert_close(b.e2s.to_torch()[0].cpu().numpy(), a.values, 5e-3)


# ---- settings -----------------------------------------------------------------
def _bare(cls=module.WeatherNext2CyclonesMini, **kwargs):
    pytest.importorskip("weathernext")
    return cls(_checkpoint({}), GRID, 2 * GRID, **kwargs)


def test_attention_follows_device_and_settings(small_config):
    model = _bare(fast=True)
    assert model.fast and model.fast_settings == module.FastSettings()
    # the default settings use the fused kernel on CUDA devices only
    kernel = model._fast_attention(on_gpu=True)
    assert kernel.func is nn_fast.FusedTileAttention
    assert kernel.keywords["products"] == "float16"
    assert model._fast_attention(on_gpu=False).func is nn_fast.BlockSparseAttention
    # the block size is the model's own unless the settings name one
    assert model._fast_attention(on_gpu=False).keywords["queries"] == 128
    assert (
        _bare(module.WeatherNext2Cyclones, fast=True)
        ._fast_attention(on_gpu=False)
        .keywords["queries"]
        == 512
    )
    model = _bare(fast=module.FastSettings(attention_block=64, encoder_block=4096))
    assert model._fast_attention(on_gpu=False).keywords["queries"] == 64

    model = _bare(fast=module.FastSettings(attention_kernel="interpret"))
    kernel = model._fast_attention(on_gpu=False)
    assert kernel.func is nn_fast.FusedTileAttention and kernel.keywords["interpret"]

    model = _bare(fast=module.FastSettings(attention_kernel=False, attention_block=0))
    assert model._fast_attention(on_gpu=True) is None  # upstream's attention


@pytest.mark.parametrize("cls", WN2_MODELS)
@pytest.mark.parametrize(
    "on_gpu,width,sorted_hint", [(True, 4, False), (True, 1, True), (False, 4, True)]
)
def test_receiver_scatter(cls, on_gpu, width, sorted_hint, small_config):
    model = _bare(cls, fast=True)
    config = fiddle_config_io.get_fiddle_config_by_name(
        f"weathernext2/configs/{cls.MODEL_NAME}"
    )
    model._fast_configure(config, on_gpu)
    network = config.predictor_kwargs["noisy_function_kwargs"]
    indices = np.array([0, 0, 2], dtype=np.int32)

    @hk.transform
    def aggregate(edges):
        for name in ("points_to_mesh_model_ctor", "mesh_to_grid_model_ctor"):
            gnn = network[name](points_name="grid")._typed_graph_gnn
            ctor = gnn._aggregate_edges_for_nodes_constructor
            with pytest.raises(ValueError, match="not sorted"):
                ctor.construct_receivers(indices[::-1], 3)
            result = ctor.construct_receivers(indices, 3)(edges)
            np.testing.assert_array_equal(
                result, [edges[0] + edges[1], edges[0] * 0, edges[2]]
            )

    jraph = nn_fast.gather_scatter_ops.jraph
    with mock.patch.object(jraph, "segment_sum", wraps=jraph.segment_sum) as scatter:
        aggregate.apply({}, None, jax.numpy.arange(3 * width).reshape(3, width, 1))
    assert [c.kwargs["indices_are_sorted"] for c in scatter.call_args_list] == [
        sorted_hint,
        sorted_hint,
    ]


def test_reduced_precision_is_checked():
    with pytest.raises(ValueError, match="requires fast=True"):
        _bare(reduced_precision=True)
    with pytest.raises(ValueError, match="reduced_precision must be a bool"):
        _bare(fast=True, reduced_precision="bfloat16")
