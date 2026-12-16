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

import inspect
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from earth2studio.data import (
    EarthmoverBrightbandIFS,
    EarthmoverBrightbandIFS_FX,
    EarthmoverCustomRepo,
    EarthmoverCustomRepo_FX,
    EarthmoverERA5,
)
from earth2studio.data.base import DataSource, ForecastSource
from earth2studio.utils.imports import OptionalDependencyFailure

LAT = np.linspace(90, -90, 9)
LON = np.array([-180.0, -90.0, 0.0, 90.0])
E2S_LON = np.array([0.0, 90.0, 180.0, 270.0])
TIMES = np.array(["2022-01-01T00:00:00", "2022-01-01T06:00:00"], dtype="datetime64[ns]")
LEAD_TIMES = np.array([0, 6, 12], dtype="timedelta64[h]").astype("timedelta64[ns]")

ERA5_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
ERA5_SINGLE_VARIABLES = (
    "blh",
    "cape",
    "cp",
    "d2m",
    "fdir",
    "fg10m",
    "fsr",
    "hcc",
    "ie",
    "lcc",
    "lsp",
    "mcc",
    "msl",
    "sd",
    "sf",
    "skt",
    "slhf",
    "sp",
    "ssr",
    "ssrd",
    "sst",
    "stl1",
    "stl2",
    "stl3",
    "stl4",
    "swvl1",
    "swvl2",
    "t2m",
    "tcc",
    "tcw",
    "tcwv",
    "tisr",
    "tp",
    "tsr",
    "u10m",
    "u100m",
    "v10m",
    "v100m",
    "zust",
)
ERA5_PRESSURE_VARIABLES = tuple(
    f"{name}{level}"
    for name in ("pv", "q", "r", "t", "u", "v", "w", "z")
    for level in ERA5_LEVELS
)
ERA5_VARIABLES = ERA5_SINGLE_VARIABLES + ERA5_PRESSURE_VARIABLES

IFS_FORECAST_DATASET_VARIABLES = (
    "100u",
    "100v",
    "10u",
    "10v",
    "2d",
    "2t",
    "cp",
    "fdir",
    "hcc",
    "lcc",
    "mcc",
    "msl",
    "sd",
    "ssrd",
    "tp",
)
IFS_FORECAST_VARIABLES = (
    "u100m",
    "v100m",
    "u10m",
    "v10m",
    "d2m",
    "t2m",
    "cp",
    "fdir",
    "hcc",
    "lcc",
    "mcc",
    "msl",
    "sd",
    "ssrd",
    "tp",
)
IFS_ANALYSIS_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
IFS_ANALYSIS_SURFACE_VARIABLES = (
    "u100m",
    "v100m",
    "u10m",
    "v10m",
    "d2m",
    "t2m",
    "hcc",
    "lcc",
    "mcc",
    "msl",
    "skt",
    "sp",
    "sst",
    "stl1",
    "stl2",
    "swvl1",
    "swvl2",
    "tcc",
    "tcw",
    "tcwv",
)
IFS_ANALYSIS_PRESSURE_VARIABLES = tuple(
    f"{name}{level}"
    for name in ("q", "t", "u", "v", "w", "z")
    for level in IFS_ANALYSIS_LEVELS
)
IFS_ANALYSIS_VARIABLES = (
    IFS_ANALYSIS_SURFACE_VARIABLES + IFS_ANALYSIS_PRESSURE_VARIABLES
)
TEST_TIME = datetime(2022, 1, 1, 0)
IFS_LIVE_TIME = (datetime.now(timezone.utc) - timedelta(days=1)).replace(
    hour=0, minute=0, second=0, microsecond=0, tzinfo=None
)


@pytest.mark.live(timeout=30)
def test_earthmover_custom_repo_fetch():
    org = os.environ.get("EARTHMOVER_ORGANIZATION")
    if not org:
        pytest.skip("EARTHMOVER_ORGANIZATION is not set")
    variable = ["t2m", "msl", "z500"]
    ds = EarthmoverCustomRepo(
        f"{org}/era5-subscription",
        group=["single/spatial", "pressure/spatial"],
        cache=False,
    )
    data = ds(TEST_TIME, variable)

    assert data.shape == (1, len(variable), 721, 1440)
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


@pytest.mark.live(timeout=30)
def test_earthmover_era5_fetch():
    time = [TEST_TIME, TEST_TIME + timedelta(hours=6)]
    variable = ["t2m", "msl", "z500"]
    ds = EarthmoverERA5(cache=False)
    data = ds(time, variable)

    assert data.shape == (len(time), len(variable), 721, 1440)
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


@pytest.mark.live(timeout=30)
def test_earthmover_brightband_ifs_fetch():
    time = [IFS_LIVE_TIME, IFS_LIVE_TIME + timedelta(hours=6)]
    variable = ["t2m", "msl"]
    ds = EarthmoverBrightbandIFS(cache=False)
    data = ds(time, variable)

    assert data.shape == (len(time), len(variable), 721, 1440)
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


@pytest.mark.live(timeout=30)
def test_earthmover_brightband_ifs_fx_fetch():
    time = IFS_LIVE_TIME
    lead_time = [timedelta(hours=0), timedelta(hours=6)]
    variable = ["t2m", "msl"]
    ds = EarthmoverBrightbandIFS_FX(cache=False)
    data = ds(time, lead_time, variable)

    assert data.shape == (1, len(lead_time), len(variable), 1801, 3600)
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


def _grid(shape: tuple[int, ...]) -> np.ndarray:
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)


def mock_earthmover_era5() -> dict[str | None, xr.Dataset]:
    levels = np.array(ERA5_LEVELS[::-1], dtype="float64")
    single_coords = {
        "valid_time": ("valid_time", TIMES),
        "lat": LAT,
        "lon": LON,
    }
    pressure_coords = {
        **single_coords,
        "pressure_level": ("pressure_level", levels),
    }
    single_dims = ("valid_time", "lat", "lon")
    pressure_dims = ("valid_time", "pressure_level", "lat", "lon")
    single_shape = (TIMES.size, LAT.size, LON.size)
    pressure_shape = (TIMES.size, levels.size, LAT.size, LON.size)
    single = xr.Dataset(
        {
            "t2m": (single_dims, _grid(single_shape)),
            "msl": (single_dims, _grid(single_shape) + 10.0),
            "fdir": (single_dims, _grid(single_shape) + 20.0),
            "sf": (
                single_dims,
                np.full(single_shape, 0.002, dtype=np.float32),
            ),
            "stl1": (single_dims, _grid(single_shape) + 40.0),
        },
        coords=single_coords,
    )
    pressure = xr.Dataset(
        {
            "q": (pressure_dims, _grid(pressure_shape)),
            "z": (pressure_dims, _grid(pressure_shape) + 30.0),
        },
        coords=pressure_coords,
    )
    pressure["pressure_level"].attrs = {
        "standard_name": "air_pressure",
        "units": "hPa",
        "axis": "Z",
    }
    single["t2m"].attrs = {"GRIB_shortName": "t2m", "units": "K"}
    single["msl"].attrs = {
        "GRIB_paramId": 151,
        "GRIB_shortName": "msl",
        "standard_name": "air_pressure_at_mean_sea_level",
        "units": "Pa",
    }
    single["fdir"].attrs = {
        "GRIB_paramId": 228021,
        "GRIB_shortName": "fdir",
        "units": "J m**-2",
    }
    single["sf"].attrs = {
        "GRIB_paramId": 144,
        "GRIB_shortName": "sf",
        "standard_name": "lwe_thickness_of_snowfall_amount",
        "units": "m of water equivalent",
    }
    single["stl1"].attrs = {
        "GRIB_paramId": 139,
        "GRIB_shortName": "stl1",
        "standard_name": "surface_temperature",
        "units": "K",
    }
    pressure["q"].attrs = {
        "GRIB_paramId": 133,
        "GRIB_shortName": "q",
        "standard_name": "specific_humidity",
        "units": "kg kg**-1",
    }
    pressure["z"].attrs = {
        "GRIB_paramId": 129,
        "GRIB_shortName": "z",
        "standard_name": "geopotential",
        "units": "m**2 s**-2",
    }
    return {
        "single/spatial": single,
        "pressure/spatial": pressure,
    }


def mock_earthmover_brightband_ifs() -> xr.Dataset:
    lead_time = np.array([0], dtype="timedelta64[h]").astype("timedelta64[ns]")
    levels = np.array(IFS_ANALYSIS_LEVELS[::-1], dtype="float64")
    valid_time = TIMES[np.newaxis, :] + lead_time[:, np.newaxis]
    coords = {
        "lead_time": ("lead_time", lead_time),
        "init_time": ("init_time", TIMES),
        "valid_time": (("lead_time", "init_time"), valid_time),
        "level": ("level", levels),
        "latitude": LAT,
        "longitude": LON,
    }
    surface_dims = ("lead_time", "init_time", "latitude", "longitude")
    level_dims = ("lead_time", "init_time", "level", "latitude", "longitude")
    surface_shape = (lead_time.size, TIMES.size, LAT.size, LON.size)
    level_shape = (lead_time.size, TIMES.size, levels.size, LAT.size, LON.size)
    ds = xr.Dataset(
        {
            "t2m": (surface_dims, _grid(surface_shape)),
            "msl": (surface_dims, _grid(surface_shape) + 10.0),
            "q": (level_dims, _grid(level_shape)),
        },
        coords=coords,
    )
    ds["level"].attrs = {
        "standard_name": "air_pressure",
        "units": "hPa",
        "axis": "Z",
    }
    ds["t2m"].attrs = {
        "GRIB_paramId": 167,
        "GRIB_shortName": "2t",
        "GRIB_cfVarName": "t2m",
        "standard_name": "air_temperature",
        "units": "K",
    }
    ds["msl"].attrs = {
        "GRIB_paramId": 151,
        "GRIB_shortName": "msl",
        "standard_name": "air_pressure_at_mean_sea_level",
        "units": "Pa",
    }
    ds["q"].attrs = {
        "GRIB_paramId": 133,
        "GRIB_shortName": "q",
        "standard_name": "specific_humidity",
        "units": "kg kg**-1",
    }
    return ds


def mock_earthmover_brightband_ifs_fx() -> xr.Dataset:
    coords = {
        "time": ("time", TIMES),
        "step": ("step", LEAD_TIMES),
        "latitude": LAT,
        "longitude": LON,
    }
    dims = ("time", "step", "latitude", "longitude")
    shape = (TIMES.size, LEAD_TIMES.size, LAT.size, LON.size)
    ds = xr.Dataset(
        {
            "2t": (dims, _grid(shape)),
            "fdir": (dims, _grid(shape) + 10.0),
            "msl": (dims, _grid(shape) + 20.0),
        },
        coords=coords,
    )
    ds["2t"].attrs = {
        "GRIB_paramId": 167,
        "GRIB_shortName": "2t",
        "units": "K",
    }
    ds["fdir"].attrs = {
        "GRIB_paramId": 228021,
        "GRIB_shortName": "fdir",
        "units": "J m**-2",
    }
    ds["msl"].attrs = {
        "GRIB_paramId": 151,
        "GRIB_shortName": "msl",
        "standard_name": "air_pressure_at_mean_sea_level",
        "units": "Pa",
    }
    return ds


_MockStore = xr.Dataset | dict[str | None, xr.Dataset]


class _FakeSession:
    def __init__(self, store: _MockStore):
        self.store = store


class _FakeRepo:
    def __init__(self, store: _MockStore):
        self.store = store

    def readonly_session(self, branch="main"):
        return _FakeSession(self.store)


@pytest.fixture
def patch_earthmover(monkeypatch):
    def _patch(store: _MockStore, client_cls=None):
        import earth2studio.data.earthmover as earthmover

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def get_repo(self, name):
                return _FakeRepo(store)

        def _open_zarr(_store, group=None, **kwargs):
            if isinstance(store, dict):
                return store[group]
            return store

        client_cls_ = client_cls or _FakeAsyncClient
        monkeypatch.setenv("EARTHMOVER_API_KEY", "test-key")
        monkeypatch.delitem(
            OptionalDependencyFailure.failures, earthmover.__file__, raising=False
        )
        monkeypatch.setattr(
            earthmover, "arraylake", SimpleNamespace(AsyncClient=client_cls_)
        )
        monkeypatch.setattr(earthmover.xr, "open_zarr", _open_zarr)
        return earthmover

    return _patch


def assert_analysis_data_array(out: xr.DataArray, variables: list[str]) -> None:
    assert list(out.dims) == ["time", "variable", "lat", "lon"]
    assert out.shape == (1, len(variables), LAT.size, LON.size)
    assert list(out.coords["variable"].values) == variables
    np.testing.assert_allclose(out.lon.values, E2S_LON)
    assert np.isfinite(out.values).all()


def assert_forecast_data_array(
    out: xr.DataArray, variables: list[str], lead_time_count: int
) -> None:
    assert list(out.dims) == ["time", "lead_time", "variable", "lat", "lon"]
    assert out.shape == (1, lead_time_count, len(variables), LAT.size, LON.size)
    assert list(out.coords["variable"].values) == variables
    np.testing.assert_allclose(out.lon.values, E2S_LON)
    assert np.isfinite(out.values).all()


class TestEarthmoverSources:
    def test_constructor_signatures(self):
        for cls in (
            EarthmoverERA5,
            EarthmoverBrightbandIFS,
            EarthmoverBrightbandIFS_FX,
        ):
            assert list(inspect.signature(cls.__init__).parameters) == [
                "self",
                "repo",
                "branch",
                "client",
                "cache",
                "verbose",
            ]

    def test_protocols(self):
        assert isinstance(EarthmoverERA5("org/repo"), DataSource)
        assert isinstance(EarthmoverBrightbandIFS("org/repo"), DataSource)
        assert isinstance(EarthmoverBrightbandIFS_FX("org/repo"), ForecastSource)

    def test_era5_supported_variables_match_marketplace_listing(self):
        assert EarthmoverERA5.VARIABLES == ERA5_VARIABLES
        assert "z500" in EarthmoverERA5.VARIABLES
        assert "pv500" in EarthmoverERA5.VARIABLES
        assert "fdir" in EarthmoverERA5.VARIABLES
        assert "sf" in EarthmoverERA5.VARIABLES
        assert "stl1" in EarthmoverERA5.VARIABLES

    def test_analysis_supported_variables_match_marketplace_listing(self):
        assert EarthmoverBrightbandIFS.VARIABLES == IFS_ANALYSIS_VARIABLES
        assert "q500" in EarthmoverBrightbandIFS.VARIABLES
        assert "fdir" not in EarthmoverBrightbandIFS.VARIABLES

    def test_forecast_supported_variables_match_marketplace_listing(self):
        assert (
            EarthmoverBrightbandIFS_FX.DATASET_VARIABLES
            == IFS_FORECAST_DATASET_VARIABLES
        )
        assert EarthmoverBrightbandIFS_FX.VARIABLES == IFS_FORECAST_VARIABLES
        assert "fdir" in EarthmoverBrightbandIFS_FX.VARIABLES
        assert "q500" not in EarthmoverBrightbandIFS_FX.VARIABLES

    def test_earthmover_era5_call_mock(self, patch_earthmover):
        patch_earthmover(mock_earthmover_era5())
        variables = ["t2m", "msl", "sf", "stl1", "q500", "z500"]
        ds = EarthmoverERA5("vandelay-industries/era5")

        out = ds(datetime(2022, 1, 1), variables)

        assert_analysis_data_array(out, variables)
        assert float(out.sel(variable="t2m").isel(time=0, lat=0, lon=0)) == 2.0
        assert float(out.sel(variable="sf").isel(time=0, lat=0, lon=0)) == 2.0

    def test_earthmover_brightband_ifs_call_mock(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs())
        variables = ["t2m", "msl", "q500"]
        ds = EarthmoverBrightbandIFS("vandelay-industries/ifs")

        out = ds(datetime(2022, 1, 1), variables)

        assert_analysis_data_array(out, variables)
        assert float(out.sel(variable="t2m").isel(time=0, lat=0, lon=0)) == 2.0

    def test_earthmover_brightband_ifs_fx_call_mock(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs_fx())
        variables = ["t2m", "fdir", "msl"]
        ds = EarthmoverBrightbandIFS_FX("vandelay-industries/ifs")

        out = ds(
            datetime(2022, 1, 1),
            [timedelta(hours=0), timedelta(hours=6)],
            variables,
        )

        assert_forecast_data_array(out, variables, lead_time_count=2)
        assert (
            float(out.sel(variable="t2m").isel(time=0, lead_time=0, lat=0, lon=0))
            == 2.0
        )

    def test_era5_available(self, patch_earthmover):
        patch_earthmover(mock_earthmover_era5())
        ds = EarthmoverERA5("vandelay-industries/era5")

        assert ds.available(datetime(2022, 1, 1, 0))
        assert ds.available(np.datetime64("2022-01-01T06:00:00"))
        assert not ds.available(datetime(1939, 12, 31, 23))
        assert not ds.available(datetime(2077, 1, 1))
        assert not ds.available(datetime(2022, 1, 1, 0, 30))

    def test_analysis_available(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs())
        ds = EarthmoverBrightbandIFS("vandelay-industries/ifs")

        assert ds.available(datetime(2022, 1, 1, 0))
        assert ds.available(np.datetime64("2022-01-01T06:00:00"))
        assert not ds.available(datetime(1999, 1, 1, 0))

    def test_forecast_available(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs_fx())
        ds = EarthmoverBrightbandIFS_FX("vandelay-industries/ifs")

        assert ds.available(datetime(2022, 1, 1, 0))
        assert ds.available(np.datetime64("2022-01-01T06:00:00"))
        assert not ds.available(datetime(1999, 1, 1, 0))


class TestEarthmoverDeprecatedNames:
    @pytest.mark.parametrize(
        "old,new",
        [
            ("EarthMoverERA5", EarthmoverERA5),
            ("EarthMoverBrightBandIFS", EarthmoverBrightbandIFS),
            ("EarthMoverBrightBandIFS_FX", EarthmoverBrightbandIFS_FX),
        ],
    )
    def test_data_source_aliases(self, old, new):
        import earth2studio.data
        import earth2studio.data.earthmover

        for module in (earth2studio.data, earth2studio.data.earthmover):
            with pytest.warns(DeprecationWarning, match=f"{old} has been renamed"):
                assert getattr(module, old) is new

    def test_new_sources_have_no_old_name(self):
        import earth2studio.data

        with pytest.raises(AttributeError):
            earth2studio.data.EarthMoverCustomRepo


class TestEarthmoverConfig:
    def test_repo_from_organization_env(self, monkeypatch):
        monkeypatch.setenv("EARTHMOVER_ORGANIZATION", "my-org")

        assert EarthmoverERA5()._repo_name == "my-org/era5-subscription"
        assert (
            EarthmoverBrightbandIFS()._repo_name
            == "my-org/ecmwf-ifs-initial-conditions-open-subscription"
        )
        assert (
            EarthmoverBrightbandIFS_FX()._repo_name
            == "my-org/ecmwf-ifs-15-day-forecast-open-subscription"
        )

    def test_explicit_repo_takes_precedence(self, monkeypatch):
        monkeypatch.setenv("EARTHMOVER_ORGANIZATION", "my-org")

        assert (
            EarthmoverERA5("other-org/custom-repo")._repo_name
            == "other-org/custom-repo"
        )
        assert (
            EarthmoverBrightbandIFS("other-org/custom-repo")._repo_name
            == "other-org/custom-repo"
        )
        assert (
            EarthmoverBrightbandIFS_FX("other-org/custom-repo")._repo_name
            == "other-org/custom-repo"
        )

    def test_missing_repo_requires_config(self, monkeypatch):
        monkeypatch.delenv("EARTHMOVER_ORGANIZATION", raising=False)

        with pytest.raises(ValueError, match="EARTHMOVER_ORGANIZATION"):
            EarthmoverERA5()

        with pytest.raises(ValueError, match="EARTHMOVER_ORGANIZATION"):
            EarthmoverBrightbandIFS()

        with pytest.raises(ValueError, match="EARTHMOVER_ORGANIZATION"):
            EarthmoverBrightbandIFS_FX()

    def test_env_api_key_used(self, patch_earthmover):
        seen = {}

        class _APIKeyClient:
            def __init__(self, token=None):
                seen["api_key"] = token

        patch_earthmover(mock_earthmover_era5(), client_cls=_APIKeyClient)
        ds = EarthmoverERA5("vandelay-industries/era5")

        ds._make_client()

        assert seen["api_key"] == os.environ["EARTHMOVER_API_KEY"]

    def test_auth_precedence(self, monkeypatch, patch_earthmover):
        earthmover = patch_earthmover(mock_earthmover_era5())
        sentinel = earthmover.arraylake.AsyncClient()
        monkeypatch.delenv("EARTHMOVER_API_KEY", raising=False)
        ds = EarthmoverERA5("vandelay-industries/era5", client=sentinel)

        assert ds._make_client() is sentinel

    def test_missing_api_key_requires_env(self, monkeypatch, patch_earthmover):
        patch_earthmover(mock_earthmover_era5())
        monkeypatch.delenv("EARTHMOVER_API_KEY", raising=False)
        ds = EarthmoverERA5("vandelay-industries/era5")

        with pytest.raises(ValueError, match="EARTHMOVER_API_KEY"):
            ds._make_client()

    def test_subscription_error(self, monkeypatch, patch_earthmover):
        class _DeniedClient:
            def __init__(self, *args, **kwargs):
                pass

            async def get_repo(self, name):
                raise RuntimeError("403 Forbidden: access denied")

        patch_earthmover(mock_earthmover_era5(), client_cls=_DeniedClient)
        monkeypatch.setenv("EARTHMOVER_API_KEY", "test-key")
        ds = EarthmoverERA5("vandelay-industries/era5")

        with pytest.raises(PermissionError, match="subscription"):
            ds(datetime(2022, 1, 1), "t2m")


class TestEarthmoverErrors:
    def test_era5_exceptions(self, patch_earthmover):
        patch_earthmover(mock_earthmover_era5())
        ds = EarthmoverERA5("vandelay-industries/era5")

        with pytest.raises(ValueError, match="not a known Earth2Studio variable"):
            ds(datetime(2022, 1, 1), "definitely_not_a_var")
        with pytest.raises(ValueError, match="Could not resolve"):
            ds(datetime(2022, 1, 1), "d2m")
        with pytest.raises(ValueError, match="on or after January 1st, 1940"):
            ds(datetime(1939, 12, 31, 23), "t2m")
        with pytest.raises(ValueError, match="1 hour interval"):
            ds(datetime(2022, 1, 1, 0, 30), "t2m")
        with pytest.raises(ValueError, match="not available"):
            ds(datetime(2022, 1, 1, 12), "t2m")

    def test_analysis_exceptions(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs())
        ds = EarthmoverBrightbandIFS("vandelay-industries/ifs")

        with pytest.raises(ValueError, match="not a known Earth2Studio variable"):
            ds(datetime(2022, 1, 1), "definitely_not_a_var")
        with pytest.raises(ValueError, match="not a known Earth2Studio variable"):
            ds(datetime(2022, 1, 1), "fdir")
        with pytest.raises(ValueError, match="Could not resolve"):
            ds(datetime(2022, 1, 1), "d2m")
        with pytest.raises(ValueError, match="not available"):
            ds(datetime(1999, 1, 1), "t2m")

    def test_forecast_exceptions(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs_fx())
        ds = EarthmoverBrightbandIFS_FX("vandelay-industries/ifs")

        with pytest.raises(ValueError, match="not a known Earth2Studio variable"):
            ds(datetime(2022, 1, 1), timedelta(hours=0), "definitely_not_a_var")
        with pytest.raises(ValueError, match="not a known Earth2Studio variable"):
            ds(datetime(2022, 1, 1), timedelta(hours=0), "q500")
        with pytest.raises(ValueError, match="not available"):
            ds(datetime(1999, 1, 1), timedelta(hours=0), "t2m")


CUSTOM_TIMES = np.array(
    ["1930-06-01T00:30:00", "1930-06-02T00:30:00"], dtype="datetime64[ns]"
)


def mock_earthmover_custom() -> dict[str | None, xr.Dataset]:
    """Private repo with a layout and time axis that fit none of the presets."""
    levels = np.array([850.0, 500.0])
    coords = {"time": ("time", CUSTOM_TIMES), "lat": LAT, "lon": LON}
    dims = ("time", "lat", "lon")
    shape = (CUSTOM_TIMES.size, LAT.size, LON.size)
    surface = xr.Dataset(
        {
            "tas": (dims, _grid(shape)),
            "psl": (dims, _grid(shape) + 10.0),
        },
        coords=coords,
    )
    surface["tas"].attrs = {"standard_name": "air_temperature", "units": "degC"}
    surface["psl"].attrs = {
        "standard_name": "air_pressure_at_mean_sea_level",
        "units": "Pa",
    }
    level_dims = ("time", "plev", "lat", "lon")
    level_shape = (CUSTOM_TIMES.size, levels.size, LAT.size, LON.size)
    upper = xr.Dataset(
        {"hus": (level_dims, _grid(level_shape))},
        coords={**coords, "plev": ("plev", levels)},
    )
    upper["plev"].attrs = {"standard_name": "air_pressure", "units": "hPa"}
    upper["hus"].attrs = {"standard_name": "specific_humidity", "units": "kg kg-1"}
    return {"daily/surface": surface, "daily/levels": upper, None: surface}


class TestEarthmoverCustomRepo:
    def test_constructor_signatures(self):
        for cls in (EarthmoverCustomRepo, EarthmoverCustomRepo_FX):
            assert list(inspect.signature(cls.__init__).parameters) == [
                "self",
                "repo",
                "group",
                "branch",
                "preprocess",
                "keep_extra_dims",
                "client",
                "cache",
                "verbose",
            ]

    def test_protocols(self):
        assert isinstance(EarthmoverCustomRepo("org/repo"), DataSource)
        assert isinstance(EarthmoverCustomRepo_FX("org/repo"), ForecastSource)

    def test_presets_are_not_custom_repos(self):
        assert not issubclass(EarthmoverERA5, EarthmoverCustomRepo)
        assert not issubclass(EarthmoverBrightbandIFS, EarthmoverCustomRepo)
        assert not issubclass(EarthmoverBrightbandIFS_FX, EarthmoverCustomRepo_FX)

    @pytest.mark.parametrize(
        "group,variables",
        [
            (None, ["t2m", "msl"]),
            ("daily/surface", ["t2m", "msl"]),
            (["daily/surface", "daily/levels"], ["t2m", "msl", "q500"]),
        ],
    )
    def test_custom_call_mock(self, patch_earthmover, group, variables):
        patch_earthmover(mock_earthmover_custom())
        ds = EarthmoverCustomRepo("my-org/private", group=group)

        # Off-hour, pre-1940 timestamps: no dataset-specific time validation.
        out = ds(datetime(1930, 6, 1, 0, 30), variables)

        assert_analysis_data_array(out, variables)
        # degC -> K unit conversion, rolled to 0..360 longitude.
        assert float(
            out.sel(variable="t2m").isel(time=0, lat=0, lon=0)
        ) == pytest.approx(2.0 + 273.15)
        if "q500" in variables:
            assert float(out.sel(variable="q500").isel(time=0, lat=0, lon=0)) == (
                LAT.size * LON.size + 2.0
            )

    def test_custom_group_is_explicit(self, patch_earthmover):
        patch_earthmover(mock_earthmover_custom())
        ds = EarthmoverCustomRepo("my-org/private", group="daily/surface")

        with pytest.raises(ValueError, match="Could not resolve"):
            ds(datetime(1930, 6, 1, 0, 30), "q500")

    def test_custom_available(self, patch_earthmover):
        patch_earthmover(mock_earthmover_custom())
        ds = EarthmoverCustomRepo(
            "my-org/private", group=["daily/surface", "daily/levels"]
        )

        assert ds.available(datetime(1930, 6, 1, 0, 30))
        assert not ds.available(datetime(1930, 6, 1, 0))
        with pytest.raises(ValueError, match="not available"):
            ds(datetime(1930, 6, 1, 0), "t2m")

    def test_custom_fx_call_mock(self, patch_earthmover):
        patch_earthmover({"forecast": mock_earthmover_brightband_ifs_fx()})
        variables = ["t2m", "msl"]
        ds = EarthmoverCustomRepo_FX("my-org/private-fx", group="forecast")

        out = ds(
            datetime(2022, 1, 1),
            [timedelta(hours=0), timedelta(hours=6)],
            variables,
        )

        assert_forecast_data_array(out, variables, lead_time_count=2)
        assert (
            float(out.sel(variable="t2m").isel(time=0, lead_time=1, lat=0, lon=0))
            == LAT.size * LON.size + 2.0
        )

    def test_custom_analysis_on_forecast_repo(self, patch_earthmover):
        patch_earthmover(mock_earthmover_brightband_ifs_fx())
        ds = EarthmoverCustomRepo("my-org/private-fx")

        with pytest.raises(ValueError, match="EarthmoverCustomRepo_FX"):
            ds(datetime(2022, 1, 1), "t2m")

    def test_custom_forecast_on_analysis_repo(self, patch_earthmover):
        patch_earthmover(mock_earthmover_custom())
        ds = EarthmoverCustomRepo_FX("my-org/private", group="daily/surface")

        with pytest.raises(ValueError, match="no lead-time/step dimension"):
            ds(datetime(1930, 6, 1, 0, 30), timedelta(hours=0), "t2m")

    def test_custom_forecast_on_scalar_step_coordinate(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/surface"].assign_coords(
            step=np.timedelta64(0, "ns")
        )
        patch_earthmover(store)
        variables = ["t2m", "msl"]

        # A scalar step coordinate (common in cfgrib output) is not a lead axis.
        out = EarthmoverCustomRepo("my-org/private")(
            datetime(1930, 6, 1, 0, 30), variables
        )
        assert_analysis_data_array(out, variables)
        with pytest.raises(ValueError, match="no lead-time/step dimension"):
            EarthmoverCustomRepo_FX("my-org/private")(
                datetime(1930, 6, 1, 0, 30), timedelta(hours=0), "t2m"
            )

    def test_preset_rejects_extra_dimension(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs().expand_dims(realization=[0, 1])
        patch_earthmover(store)
        ds = EarthmoverBrightbandIFS("vandelay-industries/ifs")

        with pytest.raises(ValueError, match=r"unsupported dimension.*realization"):
            ds(datetime(2022, 1, 1), "t2m")

    def test_custom_has_no_named_grid(self):
        assert EarthmoverCustomRepo("org/repo")._grid is None
        assert EarthmoverCustomRepo_FX("org/repo")._grid is None
        for preset in (
            EarthmoverERA5,
            EarthmoverBrightbandIFS,
            EarthmoverBrightbandIFS_FX,
        ):
            assert preset("org/repo")._grid == "latlon-0.25deg"


def mock_earthmover_cmip(calendar: str | None = None) -> dict[str | None, xr.Dataset]:
    """CMIP-style repo: non-GRIB names, height coordinates, ensemble members."""
    members = np.array(["r1i1p1f1", "r2i1p1f1"])
    if calendar is None:
        times = CUSTOM_TIMES
    else:
        times = xr.date_range(
            "2050-07-01 12:00", periods=2, freq="D", calendar=calendar, use_cftime=True
        )
    coords = {
        "time": ("time", times),
        "realization": ("realization", members),
        "lat": LAT,
        "lon": LON,
    }
    member_dims = ("time", "realization", "lat", "lon")
    member_shape = (len(times), members.size, LAT.size, LON.size)
    height_dims = ("time", "realization", "height", "lat", "lon")
    height_shape = (len(times), members.size, 2, LAT.size, LON.size)
    ds = xr.Dataset(
        {
            "tas": (member_dims, _grid(member_shape)),
            # Winds on a height dimension: 10 m and 100 m.
            "ua": (height_dims, _grid(height_shape)),
            "psl": (("time", "lat", "lon"), _grid((len(times), LAT.size, LON.size))),
        },
        coords={**coords, "height": ("height", np.array([10.0, 100.0]))},
    )
    ds["tas"].attrs = {"standard_name": "air_temperature", "units": "K"}
    ds["ua"].attrs = {"units": "m s-1"}
    ds["psl"].attrs = {
        "standard_name": "air_pressure_at_mean_sea_level",
        "units": "Pa",
    }
    return {"daily": ds}


def _first_member(ds: xr.Dataset) -> xr.Dataset:
    return ds.isel(realization=0)


CELL = {"time": 0, "lat": 0, "lon": 0}
# Value at CELL of ``_grid`` data for the first time (lon=0 is stored index 2).
CELL_VALUE = 2.0
GRID_SIZE = LAT.size * LON.size


class TestEarthmoverCustomRepoFeatures:
    T0 = datetime(1930, 6, 1, 0, 30)

    def test_extra_dimension_requires_opt_in(self, patch_earthmover):
        patch_earthmover(mock_earthmover_cmip())
        ds = EarthmoverCustomRepo("my-org/cmip", group="daily")

        with pytest.raises(
            ValueError, match=r"unsupported dimension.*realization.*keep_extra_dims"
        ):
            ds(self.T0, "t2m")

    def test_extra_dimension_is_kept_and_broadcast(self, patch_earthmover):
        store = mock_earthmover_cmip()
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/cmip", group="daily", keep_extra_dims=True)

        out = ds(self.T0, ["t2m", "msl"])

        assert list(out.dims) == ["time", "realization", "variable", "lat", "lon"]
        assert out.shape == (1, 2, 2, LAT.size, LON.size)
        assert list(out.realization.values) == ["r1i1p1f1", "r2i1p1f1"]
        t2m = out.sel(variable="t2m")
        assert float(t2m.isel(realization=0, **CELL)) == CELL_VALUE
        assert float(t2m.isel(realization=1, **CELL)) == CELL_VALUE + GRID_SIZE
        # msl has no realization dimension and is broadcast along it.
        msl = out.sel(variable="msl")
        np.testing.assert_array_equal(
            msl.isel(realization=0).values, msl.isel(realization=1).values
        )
        np.testing.assert_allclose(out.lon.values, E2S_LON)

    def test_extra_dimension_forecast(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs_fx().expand_dims(number=[0, 1, 2])
        patch_earthmover(store)
        ds = EarthmoverCustomRepo_FX("my-org/fx", keep_extra_dims=True)

        out = ds(datetime(2022, 1, 1), [timedelta(hours=0), timedelta(hours=6)], "t2m")

        assert list(out.dims) == [
            "time",
            "lead_time",
            "number",
            "variable",
            "lat",
            "lon",
        ]
        assert out.shape == (1, 2, 3, 1, LAT.size, LON.size)

    def test_single_member_is_not_broadcast_over_other_members(self, patch_earthmover):
        base = mock_earthmover_custom()["daily/surface"]
        one = base[["tas"]].expand_dims(number=[0])
        three = base[["psl"]].expand_dims(number=[0, 1, 2])
        patch_earthmover({"a": one, "b": three})
        ds = EarthmoverCustomRepo(
            "my-org/private", group=["a", "b"], keep_extra_dims=True
        )

        with pytest.raises(ValueError, match="do not share the same coordinates"):
            ds(self.T0, ["t2m", "msl"])
        # Without keeping extra dimensions the single member is dropped.
        patch_earthmover(one)
        out = EarthmoverCustomRepo("my-org/private")(self.T0, ["t2m"])
        assert_analysis_data_array(out, ["t2m"])

    def test_preprocess_selects_member(self, patch_earthmover):
        patch_earthmover(mock_earthmover_cmip())
        ds = EarthmoverCustomRepo(
            "my-org/cmip",
            group="daily",
            preprocess=lambda ds: ds.sel(realization="r2i1p1f1"),
        )

        out = ds(self.T0, ["t2m", "msl"])

        assert_analysis_data_array(out, ["t2m", "msl"])
        assert float(out.sel(variable="t2m").isel(CELL)) == CELL_VALUE + GRID_SIZE

    def test_preprocess_must_return_dataset(self, patch_earthmover):
        patch_earthmover(mock_earthmover_cmip())
        ds = EarthmoverCustomRepo(
            "my-org/cmip", group="daily", preprocess=lambda ds: ds["tas"]
        )

        with pytest.raises(TypeError, match="must return an xarray.Dataset"):
            ds(self.T0, "t2m")

    def test_preprocess_is_lazy(self, patch_earthmover):
        pytest.importorskip("dask")
        store = mock_earthmover_cmip()["daily"].chunk({"time": 1})
        patch_earthmover(store)
        calls = []

        def preprocess(ds: xr.Dataset) -> xr.Dataset:
            calls.append(ds)
            assert ds["tas"].chunks is not None
            return _first_member(ds)

        ds = EarthmoverCustomRepo("my-org/cmip", preprocess=preprocess)
        out = ds(self.T0, ["t2m", "msl"])
        ds(self.T0, ["t2m"])

        assert len(calls) == 1
        assert_analysis_data_array(out, ["t2m", "msl"])
        assert float(out.sel(variable="t2m").isel(CELL)) == CELL_VALUE

    def test_height_from_variable_id(self, patch_earthmover):
        # CMIP6 style near-surface wind with a scalar 10 m height coordinate.
        store = mock_earthmover_custom()["daily/surface"][["tas"]]
        store = store.rename({"tas": "uas"}).assign_coords(height=10.0)
        store["height"].attrs = {"standard_name": "height", "units": "m"}
        store["uas"].attrs = {"standard_name": "eastward_wind", "units": "m s-1"}
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/cmip")

        # It is the 10 m wind only, although standard_name also fits u100m.
        out = ds(self.T0, ["u10m"])
        assert float(out.isel(variable=0, **CELL)) == CELL_VALUE
        with pytest.raises(ValueError, match="Could not resolve.*preprocess"):
            ds(self.T0, "u100m")
        # Naming the variable is the explicit override.
        ds = EarthmoverCustomRepo(
            "my-org/cmip", preprocess=lambda ds: ds.rename({"uas": "u100m"})
        )
        assert_analysis_data_array(ds(self.T0, ["u100m"]), ["u100m"])

    def test_height_dimension_is_selected(self, patch_earthmover):
        store = mock_earthmover_cmip()["daily"]
        store["ua"].attrs["standard_name"] = "eastward_wind"
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/cmip", preprocess=_first_member)

        out = ds(self.T0, ["u10m", "u100m"])

        assert_analysis_data_array(out, ["u10m", "u100m"])
        u10 = float(out.sel(variable="u10m").isel(CELL))
        u100 = float(out.sel(variable="u100m").isel(CELL))
        assert (u10, u100) == (CELL_VALUE, CELL_VALUE + GRID_SIZE)

    def test_variable_named_like_the_request(self, patch_earthmover):
        patch_earthmover(mock_earthmover_cmip())

        def preprocess(ds: xr.Dataset) -> xr.Dataset:
            ds = _first_member(ds)
            return ds.assign(
                u100m=ds["ua"].sel(height=100.0), my_pressure=ds["psl"] / 100.0
            )

        ds = EarthmoverCustomRepo("my-org/cmip", group="daily", preprocess=preprocess)
        variables = ["u100m", "my_pressure", "t2m"]

        out = ds(self.T0, variables)

        assert_analysis_data_array(out, variables)
        assert float(out.sel(variable="u100m").isel(CELL)) == CELL_VALUE + GRID_SIZE
        assert float(out.sel(variable="my_pressure").isel(CELL)) == pytest.approx(
            CELL_VALUE / 100.0
        )

    def test_named_variable_takes_precedence_and_converts_units(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/surface"]
        store = store.assign(t2m=store["psl"])
        store["t2m"].attrs = {"units": "degC"}
        patch_earthmover(store)

        out = EarthmoverCustomRepo("my-org/private")(self.T0, ["t2m"])

        # ``t2m`` wins over ``tas`` (standard_name) and is converted to K.
        assert float(out.isel(variable=0, **CELL)) == pytest.approx(
            CELL_VALUE + 10.0 + 273.15
        )

    def test_named_variable_pressure_level(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/levels"].rename({"hus": "q500"})
        store["q500"].attrs = {"units": "kg kg-1"}
        patch_earthmover(store)

        out = EarthmoverCustomRepo("my-org/private")(self.T0, ["q500"])

        assert float(out.isel(variable=0, **CELL)) == CELL_VALUE + GRID_SIZE

    def test_named_variable_errors(self, patch_earthmover):
        store = mock_earthmover_cmip()
        patch_earthmover(store)
        ds = EarthmoverCustomRepo(
            "my-org/cmip", group="daily", preprocess=_first_member
        )
        with pytest.raises(
            ValueError, match=r"'ua' .* several levels along \['height'\]"
        ):
            ds(self.T0, "ua")
        with pytest.raises(ValueError, match="not a known Earth2Studio variable.*name"):
            ds(self.T0, "nope")

        patch_earthmover({"a": store["daily"], "b": store["daily"]})
        ds = EarthmoverCustomRepo(
            "my-org/cmip", group=["a", "b"], preprocess=_first_member
        )
        with pytest.raises(ValueError, match="'tas' exists in 2 groups"):
            ds(self.T0, "tas")

    def test_presets_ignore_variable_names(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs()
        store = store.assign(fdir=store["msl"])
        patch_earthmover(store)
        ds = EarthmoverBrightbandIFS("vandelay-industries/ifs")

        with pytest.raises(ValueError, match="not a known Earth2Studio variable"):
            ds(datetime(2022, 1, 1), "fdir")

    @pytest.mark.parametrize(
        "calendar,kwargs", [("noleap", {}), ("360_day", {"align_on": "date"})]
    )
    def test_cftime_calendar(self, patch_earthmover, calendar, kwargs):
        pytest.importorskip("cftime")
        patch_earthmover(mock_earthmover_cmip(calendar))

        ds = EarthmoverCustomRepo(
            "my-org/cmip", group="daily", preprocess=_first_member
        )
        with pytest.raises(ValueError, match="not datetime64.*convert_calendar"):
            ds(datetime(2050, 7, 1, 12), "t2m")

        ds = EarthmoverCustomRepo(
            "my-org/cmip",
            group="daily",
            preprocess=lambda ds: _first_member(ds).convert_calendar(
                "standard", use_cftime=False, **kwargs
            ),
        )
        out = ds(datetime(2050, 7, 1, 12), ["t2m", "msl"])
        assert_analysis_data_array(out, ["t2m", "msl"])
        assert out.time.dtype == np.dtype("datetime64[ns]")

    def test_group_without_time_dimension(self, patch_earthmover):
        store = mock_earthmover_custom()
        static = xr.Dataset(
            {"land_mask": (("lat", "lon"), _grid((LAT.size, LON.size)))},
            coords={"lat": LAT, "lon": LON},
        )
        store["static"] = static
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/private", group=["daily/surface", "static"])

        assert ds.available(self.T0)
        assert_analysis_data_array(ds(self.T0, ["t2m"]), ["t2m"])
        with pytest.raises(ValueError, match="no recognizable time coordinate"):
            ds(self.T0, "land_mask")

        ds = EarthmoverCustomRepo("my-org/private", group="static")
        assert not ds.available(self.T0)
        with pytest.raises(ValueError, match="no recognizable time coordinate"):
            ds(self.T0, "land_mask")

    def test_groups_on_different_grids(self, patch_earthmover):
        store = mock_earthmover_custom()
        store["daily/levels"] = store["daily/levels"].isel(lat=slice(0, 5))
        patch_earthmover(store)
        ds = EarthmoverCustomRepo(
            "my-org/private", group=["daily/surface", "daily/levels"]
        )

        with pytest.raises(ValueError, match="do not share the same coordinates"):
            ds(self.T0, ["t2m", "q500"])

    def test_groups_with_reordered_coordinates(self, patch_earthmover):
        store = mock_earthmover_custom()
        store["daily/levels"] = store["daily/levels"].isel(lat=slice(None, None, -1))
        patch_earthmover(store)
        ds = EarthmoverCustomRepo(
            "my-org/private", group=["daily/surface", "daily/levels"]
        )

        out = ds(self.T0, ["t2m", "q500"])

        assert_analysis_data_array(out, ["t2m", "q500"])
        np.testing.assert_array_equal(out.lat.values, LAT)
        assert float(out.sel(variable="q500").isel(CELL)) == CELL_VALUE + GRID_SIZE

    def test_empty_group_list(self):
        with pytest.raises(ValueError, match="at least one group"):
            EarthmoverCustomRepo("my-org/private", group=[])

    @pytest.mark.parametrize(
        "lon,expected,order",
        [
            # Global, odd number of points.
            (
                [-180.0, -108.0, -36.0, 36.0, 108.0],
                [36.0, 108.0, 180.0, 252.0, 324.0],
                [3, 4, 0, 1, 2],
            ),
            # Global, cell centred.
            ([-135.0, -45.0, 45.0, 135.0], [45.0, 135.0, 225.0, 315.0], [2, 3, 0, 1]),
            # Global, stored zero carrying float noise.
            ([-180.0, -90.0, -1e-11, 90.0], [0.0, 90.0, 180.0, 270.0], [2, 3, 0, 1]),
            # Regional, crossing the prime meridian: stays contiguous.
            ([-20.0, -10.0, 0.0, 10.0], [340.0, 350.0, 0.0, 10.0], [0, 1, 2, 3]),
            # Already 0..360.
            ([0.0, 90.0, 180.0, 270.0], [0.0, 90.0, 180.0, 270.0], [0, 1, 2, 3]),
        ],
    )
    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    def test_longitude_convention(self, patch_earthmover, lon, expected, order, dtype):
        base = mock_earthmover_custom()["daily/surface"]
        size = len(lon)
        columns = np.arange(size, dtype="float32")
        data = np.broadcast_to(columns, (CUSTOM_TIMES.size, LAT.size, size)).copy()
        store = xr.Dataset(
            {
                "tas": (
                    ("time", "lat", "lon"),
                    data,
                    {"units": "K", **base["tas"].attrs},
                )
            },
            coords={
                "time": base["time"],
                "lat": LAT,
                "lon": np.array(lon, dtype=dtype),
            },
        )
        store["tas"].attrs["units"] = "K"
        patch_earthmover(store)

        out = EarthmoverCustomRepo("my-org/private")(self.T0, ["t2m"])

        np.testing.assert_allclose(out.lon.values, expected, atol=1e-5)
        assert out.lon.dtype == np.dtype(dtype)
        # Each output column holds the stored column it is labelled as.
        np.testing.assert_array_equal(out.isel(time=0, variable=0, lat=0).values, order)

    def test_integer_longitude_is_widened(self, patch_earthmover):
        # int8 cannot hold the wrapped labels 340 and 350.
        base = mock_earthmover_custom()["daily/surface"]
        lon = np.array([-20, -10, 0, 10], dtype="int8")
        data = np.zeros((CUSTOM_TIMES.size, LAT.size, lon.size), dtype="float32")
        store = xr.Dataset(
            {
                "tas": (
                    ("time", "lat", "lon"),
                    data,
                    {**base["tas"].attrs, "units": "K"},
                )
            },
            coords={"time": base["time"], "lat": LAT, "lon": lon},
        )
        patch_earthmover(store)

        out = EarthmoverCustomRepo("my-org/private")(self.T0, ["t2m"])

        np.testing.assert_array_equal(out.lon.values, [340, 350, 0, 10])

    def test_height_coordinate_with_axis_z(self, patch_earthmover):
        # CF marks any vertical coordinate with axis="Z", not only pressure.
        store = mock_earthmover_cmip()["daily"]
        store["ua"].attrs["standard_name"] = "eastward_wind"
        store["height"].attrs = {"axis": "Z", "positive": "up", "units": "m"}
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/cmip", preprocess=_first_member)

        out = ds(self.T0, ["u10m", "u100m"])

        assert_analysis_data_array(out, ["u10m", "u100m"])
        assert float(out.sel(variable="u100m").isel(CELL)) == CELL_VALUE + GRID_SIZE

    @pytest.mark.parametrize("variable", ["cos_mwd", "sin_mwd"])
    def test_named_wave_direction_is_returned_as_stored(
        self, patch_earthmover, variable
    ):
        # A variable stored under this name already is the cosine or sine.
        patch_earthmover(mock_earthmover_custom()["daily/surface"])
        ds = EarthmoverCustomRepo(
            "my-org/private", preprocess=lambda ds: ds.rename({"tas": variable})
        )

        out = ds(self.T0, [variable])

        assert float(out.isel(variable=0, **CELL)) == CELL_VALUE

    def test_short_name_attribute(self, patch_earthmover):
        # dynamical.org layout: ``short_name``, and one standard_name per height.
        base = mock_earthmover_custom()["daily/surface"]["tas"]
        store = xr.Dataset(
            {
                "wind_u_10m": base,
                "wind_u_100m": base + 1.0,
                "temperature_2m": base + 2.0,
                "temperature_80m": base + 3.0,
            }
        )
        for name, short_name, standard_name, units in [
            ("wind_u_10m", "10u", "eastward_wind", "m s-1"),
            ("wind_u_100m", "100u", "eastward_wind", "m s-1"),
            ("temperature_2m", "2t", "air_temperature", "K"),
            ("temperature_80m", "t", "air_temperature", "K"),
        ]:
            store[name].attrs = {
                "short_name": short_name,
                "standard_name": standard_name,
                "units": units,
            }
        patch_earthmover(store)
        variables = ["u10m", "u100m", "t2m"]

        out = EarthmoverCustomRepo("my-org/gfs")(self.T0, variables)

        assert_analysis_data_array(out, variables)
        values = [float(out.sel(variable=v).isel(CELL)) for v in variables]
        assert values == [CELL_VALUE, CELL_VALUE + 1.0, CELL_VALUE + 2.0]

    def test_extra_dimension_order_follows_first_variable_with_it(
        self, patch_earthmover
    ):
        base = mock_earthmover_custom()["daily/surface"]
        tas = base["tas"]
        members = xr.concat(
            [tas.assign_coords(number=0), tas.assign_coords(number=1) + 100.0],
            dim="number",
        )
        store = {
            "a": base[["psl"]],
            "b": members.to_dataset(name="tas"),
            # The same members, stored in the opposite order.
            "c": members.isel(number=[1, 0]).to_dataset(name="other"),
        }
        store["b"]["tas"].attrs = tas.attrs
        store["c"]["other"].attrs = {}
        patch_earthmover(store)
        ds = EarthmoverCustomRepo(
            "my-org/private", group=["a", "b", "c"], keep_extra_dims=True
        )

        out = ds(self.T0, ["msl", "t2m", "other"])

        assert list(out.number.values) == [0, 1]
        member = out.sel(variable="other").isel(CELL)
        assert float(member.sel(number=1)) - float(member.sel(number=0)) == 100.0

    def test_short_name_does_not_override_other_metadata(self, patch_earthmover):
        # A ``short_name`` that contradicts the variable's own standard_name
        # or GRIB_paramId is a label, not an identifier.
        base = mock_earthmover_custom()["daily/surface"]["tas"]
        store = xr.Dataset({"ps": base, "wspd": base + 1.0, "td": base + 2.0})
        store["ps"].attrs = {"standard_name": "surface_air_pressure", "units": "Pa"}
        store["wspd"].attrs = {"short_name": "sp", "standard_name": "wind_speed"}
        store["td"].attrs = {"short_name": "2t", "GRIB_paramId": 168, "units": "K"}
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/private")

        out = ds(self.T0, ["sp", "d2m"])

        assert float(out.sel(variable="sp").isel(CELL)) == CELL_VALUE
        assert float(out.sel(variable="d2m").isel(CELL)) == CELL_VALUE + 2.0
        with pytest.raises(ValueError, match="Could not resolve"):
            ds(self.T0, "t2m")

    @pytest.mark.parametrize(
        "name,attrs",
        [
            ("lev", {"axis": "Z", "standard_name": "height", "units": "m"}),
            ("level", {"units": "m"}),
            ("hybrid", {"axis": "Z", "units": "1"}),
            ("depth", {"axis": "Z", "positive": "down", "units": "m"}),
        ],
    )
    def test_non_pressure_vertical_coordinate(self, patch_earthmover, name, attrs):
        # Values that would match a pressure level if read as hPa.
        store = mock_earthmover_cmip()["daily"].rename({"height": name})
        store = store.assign_coords({name: [100.0, 500.0]})
        store[name].attrs = attrs
        store["ua"].attrs["standard_name"] = "eastward_wind"
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/cmip", preprocess=_first_member)

        with pytest.raises(ValueError):
            ds(self.T0, "u500")

    def test_pressure_coordinate_names(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/levels"].rename(
            {"plev": "isobaricInhPa"}
        )
        store["isobaricInhPa"].attrs = {}
        patch_earthmover(store)

        out = EarthmoverCustomRepo("my-org/private")(self.T0, ["q850", "q500"])

        assert_analysis_data_array(out, ["q850", "q500"])
        assert float(out.sel(variable="q500").isel(CELL)) == CELL_VALUE + GRID_SIZE

    @pytest.mark.parametrize("scalar", [False, True])
    def test_single_pressure_level(self, patch_earthmover, scalar):
        store = mock_earthmover_custom()["daily/levels"].rename({"hus": "ta"})
        store["ta"].attrs = {"standard_name": "air_temperature", "units": "K"}
        store = store.sel(plev=850.0) if scalar else store.sel(plev=[850.0])
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/private")

        # The 850 hPa temperature is not the 2 m temperature.
        with pytest.raises(ValueError, match="Could not resolve"):
            ds(self.T0, "t2m")
        out = ds(self.T0, ["t850"])
        assert float(out.isel(variable=0, **CELL)) == CELL_VALUE
        with pytest.raises(ValueError, match="Could not resolve"):
            ds(self.T0, "t500")

    def test_named_variable_of_another_parameter(self, patch_earthmover):
        # ERA5 names its 100 m wind ``u100``, the id of the wind at 100 hPa.
        levels = mock_earthmover_custom()["daily/levels"].rename({"hus": "u"})
        levels = levels.assign_coords(plev=[850.0, 100.0])
        levels["u"].attrs = {"GRIB_paramId": 131, "units": "m s**-1"}
        single = mock_earthmover_custom()["daily/surface"][["tas"]]
        single = (single + 1000.0).rename({"tas": "u100"})
        single["u100"].attrs = {
            "GRIB_paramId": 228246,
            "GRIB_shortName": "100u",
            "units": "m s**-1",
        }
        patch_earthmover({"single": single, "pressure": levels})
        ds = EarthmoverCustomRepo("my-org/era5", group=["single", "pressure"])

        out = ds(self.T0, ["u100", "u100m"])

        assert float(out.sel(variable="u100").isel(CELL)) == CELL_VALUE + GRID_SIZE
        assert float(out.sel(variable="u100m").isel(CELL)) == CELL_VALUE + 1000.0

    def test_variable_in_several_groups_is_ambiguous(self, patch_earthmover):
        base = mock_earthmover_custom()["daily/surface"]
        patch_earthmover({"a": base, "b": base + 1.0})
        ds = EarthmoverCustomRepo("my-org/private", group=["a", "b"])

        with pytest.raises(ValueError, match="list only the group"):
            ds(self.T0, "t2m")

    def test_soil_level_needs_a_soil_coordinate(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/surface"][["tas"]].rename(tas="ts")
        store["ts"].attrs = {"standard_name": "surface_temperature", "units": "K"}
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/private")

        assert_analysis_data_array(ds(self.T0, ["skt"]), ["skt"])
        with pytest.raises(ValueError, match="Could not resolve"):
            ds(self.T0, "stl1")

    @pytest.mark.parametrize(
        "variable,units,stored,expected",
        [
            ("t2m", "degrees_Celsius", 20.0, 293.15),
            ("t2m", "deg_C", 20.0, 293.15),
            ("msl", "hPa", 1013.0, 101300.0),
            ("sp", "mbar", 1013.0, 101300.0),
        ],
    )
    def test_unit_spellings(self, patch_earthmover, variable, units, stored, expected):
        base = mock_earthmover_custom()["daily/surface"][["tas"]] * 0.0 + stored
        store = base.rename(tas=variable)
        store[variable].attrs = {"units": units}
        patch_earthmover(store)

        out = EarthmoverCustomRepo("my-org/private")(self.T0, [variable])

        assert float(out.isel(variable=0, **CELL)) == pytest.approx(expected)

    def test_scalar_member_is_not_broadcast_over_other_members(self, patch_earthmover):
        base = mock_earthmover_custom()["daily/surface"]
        one = base[["tas"]].assign_coords(number=0)
        three = base[["psl"]].expand_dims(number=[0, 1, 2])
        patch_earthmover({"a": one, "b": three})
        ds = EarthmoverCustomRepo(
            "my-org/private", group=["a", "b"], keep_extra_dims=True
        )

        with pytest.raises(ValueError, match="do not share the same coordinates"):
            ds(self.T0, ["t2m", "msl"])

    @pytest.mark.parametrize(
        "variables",
        [["t2m", "u10m", "msl"], ["msl", "u10m", "t2m"], ["u10m", "msl", "t2m"]],
    )
    def test_groups_with_different_scalar_coordinates(
        self, patch_earthmover, variables
    ):
        # cfgrib style: every group has its own scalar level coordinate.
        base = mock_earthmover_custom()["daily/surface"]
        t2m = base[["tas"]].assign_coords(heightAboveGround=2.0)
        u10 = base[["tas"]].rename(tas="u10").assign_coords(heightAboveGround=10.0)
        u10["u10"].attrs = {"GRIB_shortName": "10u", "units": "m s**-1"}
        msl = base[["psl"]].assign_coords(surface=0.0)
        patch_earthmover({"a": t2m, "b": u10, "c": msl})
        ds = EarthmoverCustomRepo("my-org/private", group=["a", "b", "c"])

        out = ds(self.T0, variables)

        assert_analysis_data_array(out, variables)
        assert not {"heightAboveGround", "surface"} & set(out.coords)
        # Units of one variable do not describe the stacked array.
        assert "units" not in out.attrs

    def test_scalar_forecast_step_is_not_analysis(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/surface"].assign_coords(
            step=np.timedelta64(6, "h")
        )
        patch_earthmover(store)

        with pytest.raises(ValueError, match="forecast"):
            EarthmoverCustomRepo("my-org/private")(self.T0, "t2m")

    def test_duplicate_longitude_after_wrapping(self, patch_earthmover):
        base = mock_earthmover_custom()["daily/surface"]
        lon = np.array([-180.0, -90.0, 0.0, 90.0, 180.0])
        data = np.zeros((CUSTOM_TIMES.size, LAT.size, lon.size), dtype="float32")
        store = xr.Dataset(
            {
                "tas": (
                    ("time", "lat", "lon"),
                    data,
                    {**base["tas"].attrs, "units": "K"},
                )
            },
            coords={"time": base["time"], "lat": LAT, "lon": lon},
        )
        patch_earthmover(store)

        with pytest.raises(ValueError, match="more than once"):
            EarthmoverCustomRepo("my-org/private")(self.T0, "t2m")

    def test_time_beyond_nanosecond_range(self, patch_earthmover):
        base = mock_earthmover_custom()["daily/surface"]
        times = np.array(["2290-01-01T12", "2290-01-02T12"], dtype="datetime64[s]")
        store = base.assign_coords(time=times)
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/cmip")

        assert ds.available(datetime(2290, 1, 1, 12))
        out = ds(datetime(2290, 1, 2, 12), ["t2m"])
        assert out.shape == (1, 1, LAT.size, LON.size)
        assert out.time.values[0] == np.datetime64("2290-01-02T12")
        # The second stored time, converted from degC.
        assert float(out.isel(variable=0, **CELL)) == pytest.approx(
            CELL_VALUE + GRID_SIZE + 273.15
        )

    def test_missing_group_is_named(self, patch_earthmover):
        earthmover = patch_earthmover(mock_earthmover_custom())

        def _open_zarr(_store, group=None, **kwargs):
            raise KeyError(f"group not found at path {group!r}")

        earthmover.xr.open_zarr = _open_zarr
        ds = EarthmoverCustomRepo("my-org/private", group="daily/typo")

        with pytest.raises(ValueError, match="Group 'daily/typo' was not found"):
            ds(self.T0, "t2m")

    def test_grid_checked_on_connect(self, patch_earthmover):
        base = mock_earthmover_custom()["daily/surface"]
        shuffled = base.isel(lat=[0, 2, 1, 3, 4, 5, 6, 7, 8])
        patch_earthmover(shuffled)
        ds = EarthmoverCustomRepo("my-org/private")
        with pytest.raises(ValueError, match="'lat' is not strictly monotonic"):
            ds(self.T0, "t2m")

        lat2d = np.broadcast_to(LAT[:, None], (LAT.size, LON.size))
        projected = base.rename({"lat": "y"}).assign_coords(lat=(("y", "lon"), lat2d))
        patch_earthmover(projected)
        ds = EarthmoverCustomRepo("my-org/private")
        with pytest.raises(ValueError, match="coordinate 'lat' is 2-D"):
            ds(self.T0, "t2m")

    def test_undecoded_lead_time(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs_fx().assign_coords(step=[0, 6, 12])
        patch_earthmover(store)

        with pytest.raises(ValueError, match="'step' has dtype int64, not timedelta64"):
            EarthmoverCustomRepo_FX("my-org/fx")(
                datetime(2022, 1, 1), timedelta(hours=6), "t2m"
            )

    def test_single_nonzero_lead_is_not_analysis(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs_fx().isel(step=[1])
        patch_earthmover(store)

        with pytest.raises(ValueError, match="EarthmoverCustomRepo_FX"):
            EarthmoverCustomRepo("my-org/fx")(datetime(2022, 1, 1), "t2m")
        with pytest.raises(ValueError, match="EarthmoverCustomRepo_FX"):
            EarthmoverBrightbandIFS("my-org/fx")(datetime(2022, 1, 1), "t2m")

    def test_forecast_lead_time_errors(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs_fx()
        store["surface_pressure"] = store["msl"].isel(step=0, drop=True)
        patch_earthmover(store)
        ds = EarthmoverCustomRepo_FX("my-org/fx")

        assert ds.available(datetime(2022, 1, 1))
        with pytest.raises(ValueError, match="lead times not available"):
            ds(datetime(2022, 1, 1), timedelta(hours=7), "t2m")
        with pytest.raises(
            ValueError, match="'surface_pressure' has no lead-time/step dimension"
        ):
            ds(datetime(2022, 1, 1), timedelta(hours=0), "surface_pressure")

    def test_reserved_dimension_name(self, patch_earthmover):
        store = mock_earthmover_custom()["daily/surface"].expand_dims(variable=[0, 1])
        patch_earthmover(store)
        ds = EarthmoverCustomRepo("my-org/private", keep_extra_dims=True)

        with pytest.raises(ValueError, match="dimension named 'variable'"):
            ds(self.T0, "t2m")

    def test_valid_time_auxiliary_coordinate(self, patch_earthmover):
        store = mock_earthmover_brightband_ifs().rename({"valid_time": "time"})
        patch_earthmover(store)
        ds = EarthmoverCustomRepo_FX("my-org/fx")

        out = ds(datetime(2022, 1, 1), timedelta(hours=0), ["t2m", "msl"])

        assert_forecast_data_array(out, ["t2m", "msl"], lead_time_count=1)

    @pytest.mark.asyncio
    async def test_async_fetch(self, patch_earthmover):
        patch_earthmover(mock_earthmover_custom())
        ds = EarthmoverCustomRepo("my-org/private", group="daily/surface")

        out = await ds.fetch(self.T0, ["t2m", "msl"])

        assert_analysis_data_array(out, ["t2m", "msl"])

    def test_fetch_data(self, patch_earthmover):
        from earth2studio.data import fetch_data

        store = mock_earthmover_brightband_ifs_fx()
        patch_earthmover(store)
        variables = np.array(["t2m", "msl"])
        times = np.array([np.datetime64("2022-01-01T00:00")])
        leads = np.array([np.timedelta64(0, "h"), np.timedelta64(6, "h")])

        out = fetch_data(EarthmoverCustomRepo_FX("my-org/fx"), times, variables, leads)

        assert out.shape == (1, 2, 2, LAT.size, LON.size)
        expected = store["msl"].isel(time=0, step=1).roll(longitude=-2).values
        np.testing.assert_array_equal(np.asarray(out[0, 1, 1]), expected)
