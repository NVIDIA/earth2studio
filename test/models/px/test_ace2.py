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

from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

import earth2studio.models.px.ace2 as ace_src
from earth2studio.data import ACE2p5ERA5 as ACE2p5ERA5Source
from earth2studio.data import ACE2SXSHiELDData, Random, fetch_data
from earth2studio.data.ace2 import ACE_GRID_LAT, ACE_GRID_LON
from earth2studio.grids import resolve_grid
from earth2studio.lexicon.ace import ACELexicon
from earth2studio.models.conformance import check_prognostic_contract
from earth2studio.models.px.ace2 import (
    ACE2ERA5,
    ACE2p5ERA5,
    ACE2p5ERA5_4Deg,
    ACE2p5ERA5_6H,
    ACE2SXSHiELD,
    _cftime_to_npdatetime64,
    _npdatetime64_to_cftime,
)
from earth2studio.utils.imports import OptionalDependencyFailure

# fme requires tensors to already be on its active device.
_DEVICE = ["cuda:0" if torch.cuda.is_available() else "cpu"]


def _mock_fme_batch_data(monkeypatch):
    class Batch:
        @classmethod
        def new_on_device(cls, **kwargs):
            return SimpleNamespace(**kwargs)

    monkeypatch.setattr(ace_src, "BatchData", Batch)
    monkeypatch.setattr(
        ace_src, "PrognosticState", lambda data: SimpleNamespace(_data=data)
    )


@pytest.fixture(autouse=True)
def optional_backend(monkeypatch):
    if ace_src.__file__ in OptionalDependencyFailure.failures:
        monkeypatch.delitem(OptionalDependencyFailure.failures, ace_src.__file__)

    if not hasattr(ace_src.BatchData, "new_on_device"):
        _mock_fme_batch_data(monkeypatch)


class PhooOutput:
    prediction: dict = {}


class PhooStepper(torch.nn.Module):
    prognostic_names = [
        "Q2m",
        "northward_wind_2",
        "northward_wind_6",
        "northward_wind_3",
        "air_temperature_3",
        "air_temperature_5",
        "air_temperature_1",
        "northward_wind_0",
        "eastward_wind_2",
        "surface_temperature",
        "eastward_wind_6",
        "northward_wind_5",
        "eastward_wind_5",
        "eastward_wind_4",
        "eastward_wind_7",
        "air_temperature_6",
        "specific_total_water_4",
        "air_temperature_2",
        "specific_total_water_1",
        "UGRD10m",
        "specific_total_water_7",
        "specific_total_water_5",
        "northward_wind_1",
        "specific_total_water_3",
        "VGRD10m",
        "PRESsfc",
        "air_temperature_0",
        "specific_total_water_2",
        "eastward_wind_0",
        "air_temperature_4",
        "eastward_wind_1",
        "eastward_wind_3",
        "northward_wind_4",
        "specific_total_water_6",
        "northward_wind_7",
        "TMP2m",
        "air_temperature_7",
        "specific_total_water_0",
    ]
    _input_only_names = [
        "DSWRFtoa",
        "HGTsfc",
        "global_mean_co2",
        "land_fraction",
        "ocean_fraction",
        "sea_ice_fraction",
    ]
    out_names = [
        "PRESsfc",
        "surface_temperature",
        "air_temperature_0",
        "air_temperature_1",
        "air_temperature_2",
        "air_temperature_3",
        "air_temperature_4",
        "air_temperature_5",
        "air_temperature_6",
        "air_temperature_7",
        "specific_total_water_0",
        "specific_total_water_1",
        "specific_total_water_2",
        "specific_total_water_3",
        "specific_total_water_4",
        "specific_total_water_5",
        "specific_total_water_6",
        "specific_total_water_7",
        "eastward_wind_0",
        "eastward_wind_1",
        "eastward_wind_2",
        "eastward_wind_3",
        "eastward_wind_4",
        "eastward_wind_5",
        "eastward_wind_6",
        "eastward_wind_7",
        "northward_wind_0",
        "northward_wind_1",
        "northward_wind_2",
        "northward_wind_3",
        "northward_wind_4",
        "northward_wind_5",
        "northward_wind_6",
        "northward_wind_7",
        "LHTFLsfc",
        "SHTFLsfc",
        "PRATEsfc",
        "ULWRFsfc",
        "ULWRFtoa",
        "DLWRFsfc",
        "DSWRFsfc",
        "USWRFsfc",
        "USWRFtoa",
        "tendency_of_total_water_path_due_to_advection",
        "TMP850",
        "h500",
        "TMP2m",
        "Q2m",
        "UGRD10m",
        "VGRD10m",
    ]

    def __init__(self):
        super().__init__()
        self.register_buffer("device_buffer", torch.empty(0))

    def predict_paired(self, ic, forcing_batch):
        # https://github.com/ai2cm/ace/blob/a40f16bb4d985cdcd3234b1a540b4dd764b933db/fme/ace/data_loading/batch_data.py#L23
        batch, _, lat, lon = ic._data.data[self.prognostic_names[0]].shape
        output = PhooOutput()
        output.prediction = {
            key: torch.randn(batch, 1, lat, lon, device=self.device_buffer.device)
            for key in self.out_names
        }
        return output, None


@pytest.mark.parametrize("device", _DEVICE)
def test_ACE2ERA5_call(device):
    torch.cuda.empty_cache()
    # Use a single timestamp; forcing source will handle needed adjustments
    time = np.array([np.datetime64("2001-01-01T00:00")])

    p = ACE2ERA5(PhooStepper()).to(device)

    # Build a Random data source over the model grid
    dc = p.input_coords()
    assert isinstance(dc, xr.DataArray)
    assert dc.data.nbytes == 0
    assert dc.attrs["earth2studio_grid_id"] == "gaussian-f90"
    r = Random({d: dc[d].values for d in ("lat", "lon")})

    lead_time = p.input_coords()["lead_time"]
    variable = p.input_coords()["variable"]
    x = fetch_data(r, time, variable.values, lead_time.values, device=device)
    x.attrs.update(
        {
            k: v
            for k, v in dc.attrs.items()
            if k
            not in (
                "earth2studio_kind",
                "earth2studio_schema_version",
                "earth2studio_dynamic_dims",
            )
        }
    )

    forcing = forcing_input(p, x).assign_coords(forcing_note="user metadata")
    out = p(x, forcing)
    for invalid in (
        forcing.assign_coords(variable=forcing.coords["variable"].values[::-1]),
        forcing.assign_coords(lat=forcing.lat.values[::-1]),
        forcing.assign_coords(time=forcing.time.values + np.timedelta64(6, "h")),
        forcing.assign_coords(
            lead_time=forcing.lead_time.values + np.timedelta64(6, "h")
        ),
        forcing.expand_dims(member=[0]),
    ):
        with pytest.raises(ValueError):
            p(x, invalid)
    out_coords = out.coords
    coords = x

    if not isinstance(time, Iterable):
        time = [time]

    # Validate shape and coords handshake
    assert out.shape[0] == len(time)
    assert out.shape[1] == 1  # one lead time step
    assert out.shape[3] == len(p.lat)
    assert out.shape[4] == len(p.lon)
    assert (out_coords["variable"] == p.output_coords(coords)["variable"]).all()
    assert (out_coords["time"] == time).all()
    assert out.dims == ("time", "lead_time", "variable", "lat", "lon")
    np.testing.assert_array_equal(out_coords["lat"], ACE_GRID_LAT)
    np.testing.assert_array_equal(out_coords["lon"], ACE_GRID_LON)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("device", _DEVICE)
def test_ACE2ERA5_iter(batch, device):
    torch.cuda.empty_cache()
    time = np.array([np.datetime64("2001-01-01T00:00")])

    p = ACE2ERA5(PhooStepper()).to(device)

    dc = p.input_coords()
    r = Random({d: dc[d].values for d in ("lat", "lon")})

    lead_time = p.input_coords()["lead_time"]
    variable = p.input_coords()["variable"]
    x = fetch_data(r, time, variable.values, lead_time.values, device=device)
    x.attrs.update(
        {
            k: v
            for k, v in dc.attrs.items()
            if k
            not in (
                "earth2studio_kind",
                "earth2studio_schema_version",
                "earth2studio_dynamic_dims",
            )
        }
    )

    # Add ensemble to the front
    x = x.expand_dims(batch=np.arange(batch)).copy(deep=True)
    x = x.assign_coords(remove_me="old")
    x.attrs["remove_me"] = "old"
    seen = []

    def front(state):
        if seen:
            assert "remove_me" not in state.attrs
            assert "remove_me" not in state.coords
            assert state.attrs["added"] == len(seen)
            assert state.coords["added"].item() == len(seen)
            assert state.name == "rear state"
            assert state.encoding == {"rear": len(seen)}
        return state

    def rear(state):
        seen.append(True)
        state.attrs.pop("remove_me", None)
        state = state.drop_vars("remove_me", errors="ignore")
        state.attrs["added"] = len(seen)
        state = state.assign_coords(added=len(seen))
        state.name = "rear state"
        state.encoding = {"rear": len(seen)}
        return state

    p.front_hook, p.rear_hook = front, rear
    coords = x

    p_iter = p.create_iterator(x, forcing_input(p, x))

    # First yield returns the first forecast step
    out = next(p_iter)
    out_coords = out.coords
    assert len(out.shape) == 6
    assert out.shape[0] == batch
    assert out_coords["lead_time"][0] == np.timedelta64(6, "h")

    for i in range(4):
        out = p_iter.send(forcing_input(p, out, continuation=True))
        out_coords = out.coords
        assert len(out.shape) == 6
        assert (out_coords["variable"] == p.output_coords(coords)["variable"]).all()
        assert (out_coords["batch"] == np.arange(batch)).all()
        assert (out_coords["time"] == time).all()
        assert out_coords["lead_time"][0] == np.timedelta64(6 * (i + 2), "h")
        np.testing.assert_array_equal(out_coords["lat"], ACE_GRID_LAT)
        np.testing.assert_array_equal(out_coords["lon"], ACE_GRID_LON)
        if i > 2:
            break


def forcing_input(model, x, continuation=False):
    signature = model.forcing_coords()
    leads = x.lead_time.values[-1:] + signature.lead_time.values
    if continuation:
        leads = leads[-1:]
    forcing = fetch_data(
        Random({"lat": ACE_GRID_LAT, "lon": ACE_GRID_LON}),
        x.time.values,
        signature.coords["variable"].values,
        leads,
        device=x.e2s.to_torch()[0].device,
    )
    for dim in reversed(x.dims[: x.get_axis_num("time")]):
        forcing = forcing.expand_dims({dim: x.coords[dim].values}).copy(deep=True)
    return forcing


class _DeterministicPhooStepper(PhooStepper):
    """PhooStepper variant with fixed (not torch.randn) predict_paired output.

    The shared PhooStepper.predict_paired draws unseeded torch.randn noise,
    which is fine for shape-only tests but makes the contract checker's P13
    (reproducibility) probe spuriously fail — that's a mock artifact, not a
    property of ACE2ERA5 itself.
    """

    def predict_paired(self, ic, forcing_batch):
        batch, _, lat, lon = ic._data.data[self.prognostic_names[0]].shape
        output = PhooOutput()
        output.prediction = {
            key: torch.ones(batch, 1, lat, lon, device=self.device_buffer.device)
            for key in self.out_names
        }
        return output, None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="cuda missing"
            ),
        ),
    ],
)
def test_ace2era5_input_dtype(dtype, device):
    class Float32Stepper(PhooStepper):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, kernel_size=1)

        def predict_paired(self, ic, forcing_batch):
            # Exercise the same dtype requirement as the checkpoint's layers
            # for both prognostic inputs and externally fetched forcings.
            state = self.conv(ic._data.data[self.prognostic_names[0]])
            forcing = self.conv(forcing_batch.data[self._input_only_names[0]][:, :1])
            return (
                SimpleNamespace(
                    prediction={key: state + forcing for key in self.out_names}
                ),
                None,
            )

    source = Random({"lat": ACE_GRID_LAT, "lon": ACE_GRID_LON})
    model = ACE2ERA5(Float32Stepper()).to(device)
    signature = model.input_coords()
    x = fetch_data(
        source,
        time=np.array([np.datetime64("2001-01-01T00:00")]),
        variable=signature["variable"].values,
        lead_time=signature.lead_time.values,
        device=device,
    ).astype(dtype)
    x.attrs.update(
        {
            k: v
            for k, v in signature.attrs.items()
            if k
            not in (
                "earth2studio_kind",
                "earth2studio_schema_version",
                "earth2studio_dynamic_dims",
            )
        }
    )
    before = x.copy(deep=True)

    forcing = forcing_input(model, x)
    out = model(x, forcing)
    assert out.dtype == np.float32
    assert out.e2s.to_torch()[0].device == torch.device(device)
    iterator = model.create_iterator(x, forcing)
    for step in (1, 2):
        out = (
            next(iterator)
            if step == 1
            else iterator.send(forcing_input(model, out, continuation=True))
        )
        assert out.dtype == np.float32
        assert out.lead_time.values[0] == np.timedelta64(6 * step, "h")
    iterator.close()
    xr.testing.assert_identical(x.e2s.as_numpy(), before.e2s.as_numpy())


@pytest.mark.parametrize("device", _DEVICE)
def test_ace2era5_conformance(device):
    p = ACE2ERA5(_DeterministicPhooStepper()).to(device)
    check_prognostic_contract(p, device=device)


@pytest.mark.package
@pytest.mark.parametrize("device", ["cuda:0"])
def test_ace2era5_package(device):
    torch.cuda.empty_cache()
    model = ACE2ERA5.load_model(ACE2ERA5.load_default_package())

    # Use a single timestamp; forcing source will handle needed adjustments
    time = np.array([np.datetime64("2001-01-01T00:00")])

    p = model.to(device)

    # Build a Random data source over the model grid
    dc = p.input_coords()
    r = Random({d: dc[d].values for d in ("lat", "lon")})

    lead_time = p.input_coords()["lead_time"]
    variable = p.input_coords()["variable"]
    x = fetch_data(r, time, variable.values, lead_time.values, device=device)
    x.attrs.update(
        {
            k: v
            for k, v in dc.attrs.items()
            if k
            not in (
                "earth2studio_kind",
                "earth2studio_schema_version",
                "earth2studio_dynamic_dims",
            )
        }
    )

    out = p(x, forcing_input(p, x))
    out_coords = out.coords
    coords = x

    if not isinstance(time, Iterable):
        time = [time]

    # Validate shape and coords handshake
    assert out.shape[0] == len(time)
    assert out.shape[1] == 1  # one lead time step
    assert out.shape[3] == len(p.lat)
    assert out.shape[4] == len(p.lon)
    assert (out_coords["variable"] == p.output_coords(coords)["variable"]).all()
    assert (out_coords["time"] == time).all()
    assert out.dims == ("time", "lead_time", "variable", "lat", "lon")


def test_time_conversion_helpers_roundtrip():
    dt_in = np.array(
        [
            np.datetime64("2001-01-02T03:04:05"),
            np.datetime64("2020-12-31T23:59:59"),
        ],
        dtype="datetime64[s]",
    )

    cftime_arr = _npdatetime64_to_cftime(dt_in)
    assert cftime_arr.shape == dt_in.shape
    dt_out = _cftime_to_npdatetime64(cftime_arr)
    np.testing.assert_array_equal(dt_out, dt_in)

    # Multi-dimensional shape preserved
    dt2 = dt_in.reshape(1, 2)
    cf2 = _npdatetime64_to_cftime(dt2)
    assert cf2.shape == (1, 2)
    dt2_back = _cftime_to_npdatetime64(cf2)
    np.testing.assert_array_equal(dt2_back, dt2)

    # Out-of-range years become NaT in reverse conversion
    try:
        import cftime  # local import for test
    except Exception:
        pytest.skip("cftime not available")
    cf_bad = np.array(
        [
            cftime.DatetimeProlepticGregorian(3000, 1, 1, 0, 0, 0),  # beyond supported
            cftime.DatetimeProlepticGregorian(2005, 1, 1, 0, 0, 0),  # valid
        ],
        dtype=object,
    )
    dt_bad = _cftime_to_npdatetime64(cf_bad)
    assert np.isnat(dt_bad[0])
    assert dt_bad[1] == np.datetime64("2005-01-01T00:00:00")


# (class, grid, default dt, checkpoint file, reference store)
MODELS = [
    (
        ACE2p5ERA5,
        "gaussian-f90",
        np.timedelta64(24, "h"),
        "ace2.5-era5.tar",
        "1deg-daily",
    ),
    (
        ACE2p5ERA5_6H,
        "gaussian-f90",
        np.timedelta64(6, "h"),
        "ace2.5-era5-6h.tar",
        "1deg-6hourly",
    ),
    (
        ACE2p5ERA5_4Deg,
        "gaussian-4deg",
        np.timedelta64(24, "h"),
        "ace2.5-era5-4deg.tar",
        "4deg-daily",
    ),
]


class _SmallStepper(torch.nn.Module):
    prognostic_names = ["UGRD10m", "VGRD10m", "PRESsfc"]
    _input_only_names = ["DSWRFtoa", "global_mean_co2"]
    out_names = ["UGRD10m", "VGRD10m", "PRESsfc", "PRATEsfc", "PRMSL"]

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("device_buffer", torch.empty(0))

    def predict_paired(self, ic, forcing_batch):
        batch, _, lat, lon = ic._data.data[self.prognostic_names[0]].shape
        output = PhooOutput()
        output.prediction = {
            key: torch.randn(batch, 1, lat, lon, device=self.device_buffer.device)
            for key in self.out_names
        }
        return output, None


class _Package:
    """Stands in for a Package: resolves a checkpoint name to itself."""

    def resolve(self, name: str) -> str:
        return name


def _grid_coords(model):
    grid = resolve_grid(model._GRID).coords()
    return np.asarray(grid["lat"].values), np.asarray(grid["lon"].values)


def _forcing(model, x, continuation=False):
    signature = model.forcing_coords()
    leads = x.lead_time.values[-1:] + signature.lead_time.values
    if continuation:
        leads = leads[-1:]
    lat, lon = _grid_coords(model)
    forcing = fetch_data(
        Random({"lat": lat, "lon": lon}),
        x.time.values,
        signature.coords["variable"].values,
        leads,
        device=x.e2s.to_torch()[0].device,
    )
    for dim in reversed(x.dims[: x.get_axis_num("time")]):
        forcing = forcing.expand_dims({dim: x.coords[dim].values}).copy(deep=True)
    return forcing


def _initial(model, device):
    time = np.array([np.datetime64("2014-01-01T00:00")])
    signature = model.input_coords()
    lat, lon = _grid_coords(model)
    x = fetch_data(
        Random({"lat": lat, "lon": lon}),
        time,
        signature.coords["variable"].values,
        signature.lead_time.values,
        device=device,
    )
    kept = {
        key: value
        for key, value in signature.attrs.items()
        if key
        not in (
            "earth2studio_kind",
            "earth2studio_schema_version",
            "earth2studio_dynamic_dims",
        )
    }
    x.attrs.update(kept)
    return x


@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_class_metadata(cls, grid, dt, checkpoint, store):
    assert cls._GRID == grid
    assert cls._DEFAULT_DT == dt
    assert cls._CHECKPOINT_FILE == checkpoint
    assert cls._STORE == store
    model = cls(_SmallStepper())
    lat, lon = _grid_coords(model)
    assert len(model.lat) == lat.size
    assert len(model.lon) == lon.size
    assert model._dt == dt


@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_dt_override(cls, grid, dt, checkpoint, store):
    model = cls(_SmallStepper(), dt=np.timedelta64(12, "h"))
    assert model._dt == np.timedelta64(12, "h")


@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_default_sources_read_matching_store(cls, grid, dt, checkpoint, store):
    model = cls(_SmallStepper())
    initial, forcing = model.default_sources()
    assert isinstance(initial, ACE2p5ERA5Source)
    assert isinstance(forcing, ACE2p5ERA5Source)
    assert initial.store == store
    assert forcing.store == store
    assert model.lexicon is initial.lexicon is forcing.lexicon


@pytest.mark.parametrize(
    "cls, fme_name, label",
    [
        (ACE2p5ERA5, "TMP2m_mean", "t2m:mean:24h"),
        (ACE2p5ERA5_6H, "eastward_surface_stress", "tauu:mean:6h"),
        (ACE2p5ERA5_4Deg, "WIND10m_mean", "ws10m:mean:24h"),
    ],
)
def test_ace2p5_output_declares_reference_quantity(cls, fme_name, label):
    stepper = _SmallStepper()
    stepper.out_names = [*stepper.out_names, fme_name]
    model = cls(stepper)
    output = model.output_coords(model.input_coords())
    variables = output.coords["variable"].values
    assert "tpf" in variables
    assert "tp" not in variables
    assert label in variables
    assert label in output.attrs["earth2studio_statistics"]


@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_load_model_resolves_checkpoint(
    cls, grid, dt, checkpoint, store, monkeypatch
):
    seen: list[str] = []

    def fake_load_stepper(path):
        seen.append(path)
        return _SmallStepper()

    monkeypatch.setattr(ace_src, "load_stepper", fake_load_stepper, raising=False)
    model = cls.load_model(_Package())
    assert seen == [checkpoint]
    assert model._dt == dt


@pytest.mark.parametrize("device", _DEVICE)
@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_rollout_replay_ignores_later_set_rng(
    cls, grid, dt, checkpoint, store, device
):
    model = cls(_SmallStepper()).to(device)
    model.set_rng(0)
    x = _initial(model, device)
    forcing = _forcing(model, x)
    y, state = model.initialize(x, forcing)
    assert y.lead_time.values[0] == dt
    nxt = _forcing(model, y, continuation=True)
    before = x.copy(deep=True)
    advanced, _ = model.step(y, nxt, state)
    model.set_rng(99)
    replayed, _ = model.step(y, nxt, state)
    xr.testing.assert_allclose(advanced, replayed)
    xr.testing.assert_identical(x, before)
    model.set_rng(1)
    other, _ = model.initialize(x, forcing)
    y_tensor, _ = y.e2s.to_torch()
    other_tensor, _ = other.e2s.to_torch()
    assert not torch.allclose(y_tensor, other_tensor)


@pytest.mark.parametrize("cls", [ACE2p5ERA5_4Deg, ACE2SXSHiELD])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:1",
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="requires two GPUs"
            ),
        ),
    ],
)
def test_ace_seeded_prediction_preserves_ambient_rng(cls, device, monkeypatch):
    # Stub fme's process-wide device check so the stepper can exercise an
    # explicitly placed compute device independent of the input and current GPU.
    _mock_fme_batch_data(monkeypatch)
    if device != "cpu":
        device = f"cuda:{(torch.cuda.current_device() + 1) % torch.cuda.device_count()}"
    model = cls(_SmallStepper()).to(device)
    x = _initial(model, "cpu")
    forcing = _forcing(model, x)
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()
    monkeypatch.setattr(
        torch.cuda, "manual_seed_all", lambda _: pytest.fail("seeded all CUDA devices")
    )
    model.set_rng(17)
    y, _ = model.initialize(x, forcing)
    model.set_rng(17)
    replay, _ = model.initialize(x, forcing)
    y_tensor, _ = y.e2s.to_torch()
    replay_tensor, _ = replay.e2s.to_torch()
    assert y_tensor.device == torch.device(device)
    torch.testing.assert_close(y_tensor, replay_tensor, rtol=0, atol=0)
    assert torch.equal(cpu_state, torch.get_rng_state())
    for index, before in enumerate(cuda_states):
        assert torch.equal(before, torch.cuda.get_rng_state(index))


@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_set_rng_signature(cls, grid, dt, checkpoint, store):
    model = cls(_SmallStepper())
    assert model.stochastic is True
    model.set_rng(0)
    assert model._rng is not None


@pytest.mark.parametrize("device", _DEVICE)
@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_conformance(cls, grid, dt, checkpoint, store, device):
    model = cls(_SmallStepper()).to(device)
    assert check_prognostic_contract(model, device=device) == [
        "P21: checkpoint serialization requires component-specific tests"
    ]


@pytest.mark.package
@pytest.mark.parametrize("device", _DEVICE)
@pytest.mark.parametrize("cls, grid, dt, checkpoint, store", MODELS)
def test_ace2p5_package(cls, grid, dt, checkpoint, store, device):
    """Loads the real checkpoint from Hugging Face and steps it once."""
    model = cls.load_model(cls.load_default_package()).to(device)
    initial, forcing = model.default_sources()
    model.set_rng(0)
    signature = model.input_coords()
    x = fetch_data(
        initial,
        np.array([np.datetime64("2014-01-01T00:00")]),
        signature.coords["variable"].values,
        signature.lead_time.values,
        device=device,
    )
    x.attrs.update(
        {
            key: value
            for key, value in signature.attrs.items()
            if key
            not in (
                "earth2studio_kind",
                "earth2studio_schema_version",
                "earth2studio_dynamic_dims",
            )
        }
    )
    fsig = model.forcing_coords()
    leads = x.lead_time.values[-1:] + fsig.lead_time.values
    frc = fetch_data(
        forcing,
        x.time.values,
        fsig.coords["variable"].values,
        leads,
        device=device,
    )
    for dim in reversed(x.dims[: x.get_axis_num("time")]):
        frc = frc.expand_dims({dim: x.coords[dim].values}).copy(deep=True)
    y, state = model.initialize(x, frc)
    assert y.lead_time.values[0] == dt
    y_tensor, _ = y.e2s.to_torch()
    assert bool(torch.isfinite(y_tensor).all())


def test_ace2s_xshield_msl_lexicon():
    assert ACELexicon["msl"][0] == "PRMSL"
    assert ACELexicon.get_e2s_from_fme("PRMSL") == "msl"


def test_ace2s_xshield_default_sources():
    model = ACE2SXSHiELD(_SmallStepper())
    initial, forcing = model.default_sources()
    assert isinstance(initial, ACE2SXSHiELDData)
    assert isinstance(forcing, ACE2SXSHiELDData)
    assert initial._mode == "initial_conditions"
    assert forcing._mode == "forcing"
    assert initial._HF_REPO_ID == "allenai/HiRO-ACEv2"


@pytest.mark.parametrize("device", _DEVICE)
def test_ace2s_xshield_rollout_replay_ignores_later_set_rng(device):
    model = ACE2SXSHiELD(_SmallStepper()).to(device)
    model.set_rng(0)
    x = _initial(model, device)
    forcing = _forcing(model, x)
    y, state = model.initialize(x, forcing)
    assert "tp" in set(y.coords["variable"].values)
    assert "msl" in set(y.coords["variable"].values)
    assert y.lead_time.values[0] == np.timedelta64(6, "h")
    nxt = _forcing(model, y, continuation=True)
    before = x.copy(deep=True)
    advanced, _ = model.step(y, nxt, state)
    model.set_rng(99)
    replayed, _ = model.step(y, nxt, state)
    xr.testing.assert_allclose(advanced, replayed)
    xr.testing.assert_identical(x, before)
    model.set_rng(1)
    other, _ = model.initialize(x, forcing)
    y_tensor, _ = y.e2s.to_torch()
    other_tensor, _ = other.e2s.to_torch()
    assert not torch.allclose(y_tensor, other_tensor)


@pytest.mark.parametrize("device", _DEVICE)
def test_ace2s_xshield_conformance(device):
    model = ACE2SXSHiELD(_SmallStepper()).to(device)
    assert check_prognostic_contract(model, device=device) == [
        "P21: checkpoint serialization requires component-specific tests"
    ]
