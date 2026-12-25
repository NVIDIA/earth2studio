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


import datetime
import pathlib
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

import earth2studio.data.ace2 as ace2_module
from earth2studio.data import ACE2ERA5Data, ACE2SXSHiELDData


@pytest.fixture
def ace2_download(monkeypatch, tmp_path):
    """Exercise NetCDF loading and caching without downloading annual HF files."""
    lat = np.array([-0.5, 0.5], dtype=np.float32)
    lon = np.array([0.5, 1.5, 2.5], dtype=np.float32)
    monkeypatch.setattr(ace2_module, "ACE_GRID_LAT", lat)
    monkeypatch.setattr(ace2_module, "ACE_GRID_LON", lon)
    monkeypatch.setattr(ace2_module, "datasource_cache_root", lambda: str(tmp_path))

    def download(remote_path, local_path):
        year = int(pathlib.Path(remote_path).stem.rsplit("_", 1)[1])
        times = np.array(
            [f"{year}-{date}" for date in ["01-01T00", "01-01T12", "02-01", "04-01"]],
            dtype="datetime64[ns]",
        )
        values = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
        names = (
            ["surface_temperature", "DSWRFtoa"]
            if "/forcing_data/" in remote_path
            else [
                "surface_temperature",
                "eastward_wind_3",
                "northward_wind_3",
                "UGRD10m",
                "TMP2m",
            ]
        )
        dataset = xr.Dataset(
            {
                name: (("time", "latitude", "longitude"), values + i)
                for i, name in enumerate(names)
            },
            coords={"time": times, "latitude": lat, "longitude": lon},
        )
        dataset["global_mean_co2"] = ("time", np.arange(400.0, 404.0))
        dataset.to_netcdf(local_path, engine="netcdf4")

    get_file = Mock(side_effect=download)
    monkeypatch.setattr(ace2_module.HfFileSystem, "get_file", get_file)
    return get_file


@pytest.mark.parametrize(
    "time",
    [
        datetime.datetime(year=2001, month=1, day=1, hour=0),
        [
            datetime.datetime(year=2001, month=1, day=1, hour=0),
            datetime.datetime(year=2001, month=1, day=1, hour=12),
        ],
        np.array([np.datetime64("2001-01-01T00:00")]),
    ],
)
@pytest.mark.parametrize("variable", [["skt", "mtdwswrf"], ["global_mean_co2"]])
def test_ace2era5_forcing_fetch(time, variable, ace2_download):

    ds = ACE2ERA5Data(mode="forcing", cache=False)
    da = ds(time, variable)

    if isinstance(variable, str):
        variable = [variable]
    if isinstance(time, datetime.datetime):
        time = [time]

    assert da.shape[0] == len(time)
    assert da.shape[1] == len(variable)
    assert da.shape[2] == len(ds.lat)
    assert da.shape[3] == len(ds.lon)
    assert np.array_equal(da.coords["variable"].values, np.array(variable))
    assert not np.isnan(da.values).any()


@pytest.mark.parametrize(
    "time",
    [
        datetime.datetime(year=2001, month=1, day=1, hour=0),
        [
            datetime.datetime(year=2020, month=1, day=1, hour=0),
            datetime.datetime(year=2020, month=2, day=1, hour=0),
        ],
        np.array([np.datetime64("2020-01-01T00:00")]),
    ],
)
@pytest.mark.parametrize("variable", [["skt", "u3k", "v3k", "u10m"]])
def test_ace2era5_ic_fetch(time, variable, ace2_download):
    ds = ACE2ERA5Data(mode="initial_conditions", cache=False)
    da = ds(time, variable)
    if isinstance(variable, str):
        variable = [variable]
    if isinstance(time, datetime.datetime):
        time = [time]
    assert da.shape[0] == len(time)
    assert da.shape[1] == len(variable)
    assert da.shape[2] == len(ds.lat)
    assert da.shape[3] == len(ds.lon)
    assert np.array_equal(da.coords["variable"].values, np.array(variable))
    assert not np.isnan(da.values).any()


@pytest.mark.parametrize(
    "time",
    [np.array([np.datetime64("1979-04-01T00:00")])],
)
@pytest.mark.parametrize("variable", [["t2m"]])
@pytest.mark.parametrize("cache", [True, False])
def test_ace2era5_cache(time, variable, cache, ace2_download):

    ds = ACE2ERA5Data(cache=cache)

    data = ds(time, variable)
    shape = data.shape

    assert shape[0] == time.shape[0]
    assert shape[1] == len(variable)
    assert shape[2] == len(ds.lat)
    assert shape[3] == len(ds.lon)
    assert not np.isnan(data.values).any()
    # Cache should be present
    assert pathlib.Path(ds.cache).is_dir() == cache
    assert ace2_download.call_count == 1

    # Load from cache or refetch
    data = ds(time, variable[0])
    shape = data.shape

    assert shape[0] == time.shape[0]
    assert shape[1] == len(variable)
    assert shape[2] == len(ds.lat)
    assert shape[3] == len(ds.lon)
    assert not np.isnan(data.values).any()
    assert pathlib.Path(ds.cache).is_dir() == cache
    assert ace2_download.call_count == (1 if cache else 2)


def test_ace2era5_initial_conditions_year_validation():
    ds = ACE2ERA5Data(mode="initial_conditions")
    # 1981 is not an allowed IC year
    with pytest.raises(ValueError):
        ds(datetime.datetime(year=1981, month=1, day=1, hour=0), ["skt"])


def test_ace2era5_forcing_static_fields_expand_multiple_times(monkeypatch, tmp_path):
    times = np.array(
        ["1950-01-01T00:00:00", "1950-01-01T06:00:00"], dtype="datetime64[ns]"
    )
    lat = np.array([-0.5, 0.5], dtype=np.float32)
    lon = np.array([0.5, 1.5, 2.5], dtype=np.float32)
    dataset = xr.Dataset(
        data_vars={
            "surface_temperature": (
                ("time", "lat", "lon"),
                np.arange(12, dtype=np.float32).reshape(2, 2, 3),
            ),
            "HGTsfc": (("lat", "lon"), np.full((2, 3), 10.0, dtype=np.float32)),
            "global_mean_co2": (("time",), np.array([400.0, 401.0], dtype=np.float32)),
        },
        coords={"time": times, "lat": lat, "lon": lon},
    )

    monkeypatch.setattr(ace2_module, "datasource_cache_root", lambda: str(tmp_path))
    monkeypatch.setattr(ace2_module.xr, "open_dataset", lambda *_, **__: dataset)

    ds = ACE2ERA5Data(mode="forcing", cache=True, verbose=False)
    ds.lat = lat
    ds.lon = lon

    cache_file = pathlib.Path(ds.cache) / "forcing_data" / "forcing_1950.nc"
    cache_file.parent.mkdir(parents=True)
    cache_file.touch()

    da = ds(times, ["skt", "z", "global_mean_co2"])

    assert da.dims == ("time", "variable", "lat", "lon")
    assert da.shape == (2, 3, 2, 3)
    assert np.array_equal(da.coords["time"].values, times)
    assert np.array_equal(
        da.coords["variable"].values,
        np.array(["skt", "z", "global_mean_co2"], dtype=object),
    )
    assert np.all(da.sel(variable="z").values == 10.0)
    assert np.all(da.sel(variable="global_mean_co2").values[0] == 400.0)
    assert np.all(da.sel(variable="global_mean_co2").values[1] == 401.0)


def test_ace2era5_co2_fn_override(ace2_download):
    # Define a CO2 function that returns predictable values per-time
    def co2_fn(times):
        # times is a list of datetimes; return array with ascending values
        return np.array([410.0 + i for i, _ in enumerate(times)], dtype=np.float32)

    ds = ACE2ERA5Data(mode="forcing", co2_fn=co2_fn, cache=False)
    times = [
        datetime.datetime(2001, 1, 1, 0),
        datetime.datetime(2001, 1, 1, 12),
    ]
    da = ds(times, ["global_mean_co2"])  # dims: [time, variable, lat, lon]

    # For each time index, the value across all lat/lon should equal co2_fn(times)[i]
    expected = co2_fn(times)
    # Remove variable dimension (size 1)
    vals = da.values[:, 0, :, :]
    # Check each time slice is constant and equals expected
    for i in range(len(times)):
        assert np.allclose(vals[i], expected[i])


# Each forcing download is roughly 557 MB. Keep one live check per mode; the
# input variants, cache behavior, and CO2 override are covered locally above.
@pytest.mark.live(timeout=60)
@pytest.mark.parametrize(
    "mode, time, variable",
    [
        (
            "forcing",
            [datetime.datetime(2001, 1, 1), datetime.datetime(2001, 1, 1, 12)],
            ["skt", "mtdwswrf", "global_mean_co2"],
        ),
        (
            "initial_conditions",
            [datetime.datetime(2020, 1, 1), datetime.datetime(2020, 2, 1)],
            ["skt", "u3k", "v3k", "u10m"],
        ),
    ],
)
def test_ace2era5_live_fetch(mode, time, variable, monkeypatch, tmp_path):
    monkeypatch.setattr(ace2_module, "datasource_cache_root", lambda: str(tmp_path))
    ds = ACE2ERA5Data(mode=mode, cache=False)
    da = ds(time, variable)

    assert da.dims == ("time", "variable", "lat", "lon")
    assert da.shape == (len(time), len(variable), 180, 360)
    np.testing.assert_array_equal(
        da.time.values, np.array(time, dtype="datetime64[ns]")
    )
    np.testing.assert_array_equal(da.coords["variable"].values, variable)
    assert not np.isnan(da.values).any()


@pytest.mark.parametrize(
    "mode, filename, second",
    [
        ("initial_conditions", "initial_conditions/ic_2014.nc", 0),
        ("forcing", "forcing_data/forcing_2014.nc", 37),
    ],
)
def test_ace2s_xshield_julian_time_labels(
    monkeypatch, tmp_path, mode, filename, second
):
    cftime = pytest.importorskip("cftime")
    times = [cftime.DatetimeJulian(2014, month, 1, 0, 0, second) for month in (1, 2)]
    src = ACE2SXSHiELDData(mode=mode, verbose=False)
    lat, lon = src.lat, src.lon
    values = np.stack(
        [np.full((len(lat), len(lon)), month, dtype=np.float32) for month in (1, 2)]
    )
    dataset = xr.Dataset(
        data_vars={"UGRD10m": (("time", "latitude", "longitude"), values)},
        coords={
            "time": xr.DataArray(times, dims="time"),
            "latitude": lat,
            "longitude": lon,
        },
    )

    monkeypatch.setattr(ace2_module, "datasource_cache_root", lambda: str(tmp_path))
    downloads = []

    def get_file(self, hf_path, local_path):
        downloads.append(hf_path)
        dataset.to_netcdf(local_path, engine="netcdf4")

    monkeypatch.setattr(ace2_module.HfFileSystem, "get_file", get_file)
    requested = [datetime.datetime(2014, m, 1, 0, 0, second) for m in (1, 2)]
    da = src(requested, ["u10m"])
    xr.testing.assert_identical(da, src(requested, ["u10m"]))
    assert downloads == [f"allenai/HiRO-ACEv2/{filename}"]

    assert da.dims == ("time", "variable", "lat", "lon")
    assert np.array_equal(
        da.coords["time"].values,
        np.array(requested, dtype="datetime64[ns]"),
    )
    assert np.all(da.isel(time=0).values == 1.0)
    assert np.all(da.isel(time=1).values == 2.0)
