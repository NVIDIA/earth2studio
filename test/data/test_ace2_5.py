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

import asyncio
import datetime

import numpy as np
import pytest
import xarray as xr

import earth2studio.data.ace2_5 as ace2_5_mod
from earth2studio.data import ACE2p5ERA5Data
from earth2studio.lexicon.ace import ACELexicon


def _write_store(path, lat_n: int, lon_n: int, times: list[np.datetime64]) -> None:
    rng = np.random.default_rng(0)
    shape = (len(times), lat_n, lon_n)
    lat = np.linspace(-80.0, 80.0, lat_n)
    lon = np.linspace(0.0, 360.0, lon_n, endpoint=False)
    data_vars = {
        "air_temperature_0": (
            ("time", "latitude", "longitude"),
            rng.random(shape).astype("f4") + 250.0,
        ),
        "PRESsfc": (
            ("time", "latitude", "longitude"),
            rng.random(shape).astype("f4") + 1e5,
        ),
        "HGTsfc": (("latitude", "longitude"), rng.random((lat_n, lon_n)).astype("f4")),
        "global_mean_co2": (("time",), np.full(len(times), 420.0)),
    }
    ds = xr.Dataset(
        data_vars,
        coords={
            "time": np.asarray(times, dtype="datetime64[ns]"),
            "latitude": lat,
            "longitude": lon,
        },
    )
    ds.to_zarr(path)


@pytest.fixture
def local_stores(tmp_path, monkeypatch):
    """Point the data source at small synthetic stores with the real layout."""
    times = [np.datetime64(f"2014-01-0{d}T00:00") for d in (1, 2, 3)]
    _write_store(tmp_path / "daily.zarr", 180, 360, times)
    _write_store(tmp_path / "four.zarr", 45, 90, times)
    monkeypatch.setattr(ace2_5_mod, "ACE2P5_BUCKET", str(tmp_path))
    monkeypatch.setattr(
        ace2_5_mod,
        "_STORE_PATHS",
        {
            "1deg-daily": "daily.zarr",
            "1deg-6hourly": "daily.zarr",
            "4deg-daily": "four.zarr",
        },
    )
    return tmp_path


def test_fetch_grid_and_variable_order(local_stores):
    src = ACE2p5ERA5Data(store="1deg-daily")
    times = [datetime.datetime(2014, 1, 2), datetime.datetime(2014, 1, 1)]
    da = src(times, ["sp", "t0k"])
    assert da.dims == ("time", "variable", "lat", "lon")
    assert da.shape == (2, 2, 180, 360)
    assert list(da.coords["variable"].values) == ["sp", "t0k"]
    assert da.attrs["earth2studio_grid_id"] == "gaussian-f90"
    assert np.isfinite(da.values).all()
    # Requested order is preserved in time
    assert str(da.time.values[0])[:10] == "2014-01-02"


def test_static_and_time_only_variables(local_stores):
    src = ACE2p5ERA5Data(store="1deg-daily")
    da = src(
        [datetime.datetime(2014, 1, 1), datetime.datetime(2014, 1, 2)],
        ["z", "global_mean_co2"],
    )
    assert da.shape == (2, 2, 180, 360)
    # Static field repeats across time; the CO2 series is constant over the grid.
    np.testing.assert_array_equal(
        da.sel(variable="z").values[0], da.sel(variable="z").values[1]
    )
    co2 = da.sel(variable="global_mean_co2").values
    np.testing.assert_allclose(co2, 420.0)


def test_co2_override(local_stores):
    src = ACE2p5ERA5Data(
        store="1deg-daily",
        co2_fn=lambda t: np.full(len(t), 500.0, dtype=np.float32),
    )
    da = src([datetime.datetime(2014, 1, 1)], ["global_mean_co2"])
    np.testing.assert_allclose(da.values, 500.0)


def test_4deg_store_grid(local_stores):
    src = ACE2p5ERA5Data(store="4deg-daily")
    da = src([datetime.datetime(2014, 1, 1)], ["sp"])
    assert da.shape == (1, 1, 45, 90)
    assert da.attrs["earth2studio_grid_id"] == "gaussian-4deg"
    assert src.lat.size == 45
    assert src.lon.size == 90


def test_async_fetch_matches_call(local_stores):
    src = ACE2p5ERA5Data(store="1deg-daily")
    times = [datetime.datetime(2014, 1, 1)]
    direct = src(times, ["sp"])
    fetched = asyncio.run(src.fetch(times, ["sp"]))
    xr.testing.assert_identical(direct, fetched)


def test_time_outside_store_raises(local_stores):
    src = ACE2p5ERA5Data(store="1deg-daily")
    with pytest.raises(ValueError, match="not available"):
        src([datetime.datetime(1939, 12, 31)], ["sp"])


def test_missing_variable_raises(local_stores):
    src = ACE2p5ERA5Data(store="1deg-daily")
    # t850 maps to TMP850, which the synthetic store does not contain
    with pytest.raises(KeyError, match="not in the 1deg-daily store"):
        src([datetime.datetime(2014, 1, 1)], ["t850"])


def test_unknown_variable_raises(local_stores):
    src = ACE2p5ERA5Data(store="1deg-daily")
    with pytest.raises(KeyError, match="Unknown ACE2.5-ERA5 variable"):
        src([datetime.datetime(2014, 1, 1)], ["not_a_variable"])


def test_unknown_store_raises():
    with pytest.raises(ValueError, match="store must be one of"):
        ACE2p5ERA5Data(store="2deg-daily")  # type: ignore[arg-type]


def test_lexicon_names_for_daily_means_and_stress():
    assert ACELexicon["sp_mean"][0] == "PRESsfc_mean"
    assert ACELexicon["t2m_mean"][0] == "TMP2m_mean"
    assert ACELexicon["q2m_mean"][0] == "Q2m_mean"
    assert ACELexicon["u10m_mean"][0] == "UGRD10m_mean"
    assert ACELexicon["v10m_mean"][0] == "VGRD10m_mean"
    assert ACELexicon["wind10m_mean"][0] == "WIND10m_mean"
    assert ACELexicon["skt_mean"][0] == "surface_temperature_mean"
    assert ACELexicon.get_e2s_from_fme("eastward_surface_stress") == "ewss"
    assert ACELexicon.get_e2s_from_fme("northward_surface_stress") == "nsss"


@pytest.mark.live(timeout=300)
@pytest.mark.parametrize(
    "store, time",
    [
        ("1deg-daily", datetime.datetime(2014, 1, 1)),
        ("1deg-6hourly", datetime.datetime(2014, 1, 1, 6)),
        ("4deg-daily", datetime.datetime(2014, 1, 1)),
    ],
)
def test_ace2p5era5_live_fetch(store, time):
    src = ACE2p5ERA5Data(store=store)
    da = src([time], ["sp", "t0k", "u10m", "mtdwswrf", "z", "global_mean_co2"])
    assert da.shape[0] == 1
    assert da.shape[1] == 6
    assert da.shape[2] == len(src.lat)
    assert da.shape[3] == len(src.lon)
    assert not np.isnan(da.values).any()
