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
import threading

import numpy as np
import pytest
import xarray as xr

import earth2studio.data.ai2 as ai2
from earth2studio.data import ACE2p5ERA5, fetch_data
from earth2studio.grids import resolve_grid
from earth2studio.lexicon.ace import ACE2p5ERA5Lexicon, ACELexicon


def _write_store(path, grid_id, times, invalid_axis=None) -> None:
    rng = np.random.default_rng(0)
    coords = resolve_grid(grid_id).coords()
    lat = coords["lat"].values.astype("f4")
    lon = coords["lon"].values.astype("f4")
    if invalid_axis == "latitude":
        lat = lat[::-1]
    elif invalid_axis == "longitude":
        lon = lon - lon[0]
    shape = (len(times), len(lat), len(lon))
    data_vars = {
        "air_temperature_0": (
            ("time", "latitude", "longitude"),
            rng.random(shape).astype("f4") + 250.0,
        ),
        "PRESsfc": (
            ("time", "latitude", "longitude"),
            rng.random(shape).astype("f4") + 1e5,
        ),
        "HGTsfc": (
            ("latitude", "longitude"),
            rng.random((len(lat), len(lon))).astype("f4"),
        ),
        "global_mean_co2": (("time",), np.full(len(times), 420.0)),
        "PRATEsfc": (("time", "latitude", "longitude"), np.full(shape, 0.001, "f4")),
        "TMP2m_mean": (("time", "latitude", "longitude"), np.full(shape, 290.0, "f4")),
        "WIND10m_mean": (("time", "latitude", "longitude"), np.full(shape, 10.0, "f4")),
        "eastward_surface_stress": (
            ("time", "latitude", "longitude"),
            np.full(shape, 0.2, "f4"),
        ),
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
    _write_store(tmp_path / "daily.zarr", "gaussian-f90", times)
    _write_store(tmp_path / "four.zarr", "gaussian-4deg", times)
    monkeypatch.setattr(ai2, "ACE2P5_BUCKET", str(tmp_path))
    monkeypatch.setattr(
        ai2,
        "_STORE_PATHS",
        {
            "1deg-daily": "daily.zarr",
            "1deg-6hourly": "daily.zarr",
            "4deg-daily": "four.zarr",
        },
    )
    return tmp_path


def test_fetch_grid_and_variable_order(local_stores):
    src = ACE2p5ERA5(store="1deg-daily")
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
    src = ACE2p5ERA5(store="1deg-daily")
    times = [datetime.datetime(2014, 1, 1), datetime.datetime(2014, 1, 2)]
    da = src(times, ["z", "global_mean_co2"])
    assert da.shape == (2, 2, 180, 360)
    # Static field repeats across time; the CO2 series is constant over the grid.
    static = src(times, ["z"])
    xr.testing.assert_identical(da.sel(variable=["z"]), static)
    with xr.open_zarr(local_stores / "daily.zarr") as raw:
        np.testing.assert_array_equal(
            static.sel(variable="z").values,
            np.broadcast_to(raw["HGTsfc"].values * 9.80665, (2, 180, 360)),
        )
        np.testing.assert_array_equal(
            src(times, "orog").sel(variable="orog").values,
            np.broadcast_to(raw["HGTsfc"].values, (2, 180, 360)),
        )
    co2 = da.sel(variable="global_mean_co2").values
    np.testing.assert_allclose(co2, 420.0)


def test_co2_override(local_stores):
    src = ACE2p5ERA5(
        store="1deg-daily",
        co2_fn=lambda t: np.full(len(t), 500.0, dtype=np.float32),
    )
    da = src([datetime.datetime(2014, 1, 1)], ["global_mean_co2"])
    np.testing.assert_allclose(da.values, 500.0)


def test_4deg_store_grid(local_stores):
    src = ACE2p5ERA5(store="4deg-daily")
    da = src([datetime.datetime(2014, 1, 1)], ["sp"])
    assert da.shape == (1, 1, 45, 90)
    assert da.attrs["earth2studio_grid_id"] == "gaussian-4deg"
    assert src.lat.size == 45
    assert src.lon.size == 90


@pytest.mark.parametrize("axis", ["latitude", "longitude"])
def test_mismatched_grid_rejected(local_stores, monkeypatch, axis):
    _write_store(
        local_stores / "invalid.zarr",
        "gaussian-4deg",
        [np.datetime64("2014-01-01")],
        invalid_axis=axis,
    )
    monkeypatch.setitem(ai2._STORE_PATHS, "4deg-daily", "invalid.zarr")
    with pytest.raises(ValueError, match=f"{axis} does not match"):
        ACE2p5ERA5("4deg-daily")(datetime.datetime(2014, 1, 1), "sp")


def test_precipitation_flux_is_not_accumulated_depth(local_stores):
    src = ACE2p5ERA5()
    time = datetime.datetime(2014, 1, 1)
    np.testing.assert_allclose(src(time, "tpf").values, 0.001)
    with pytest.raises(KeyError, match="precipitation flux"):
        src(time, "tp")


def test_async_fetch_matches_call(local_stores):
    class ObservedSource(ACE2p5ERA5):
        def __call__(self, *args, **kwargs):
            self.call_thread = threading.get_ident()
            return super().__call__(*args, **kwargs)

    src = ObservedSource(store="1deg-daily")
    times = [datetime.datetime(2014, 1, 1)]
    direct = src(times, ["sp"])
    fetched = asyncio.run(src.fetch(times, ["sp"]))
    assert src.call_thread != threading.get_ident()
    xr.testing.assert_identical(direct, fetched)


def test_time_outside_store_raises(local_stores):
    src = ACE2p5ERA5(store="1deg-daily")
    with pytest.raises(ValueError, match="not available"):
        src([datetime.datetime(1939, 12, 31)], ["sp"])


def test_missing_variable_raises(local_stores):
    src = ACE2p5ERA5(store="1deg-daily")
    # t850 maps to TMP850, which the synthetic store does not contain
    with pytest.raises(KeyError, match="not in the 1deg-daily store"):
        src([datetime.datetime(2014, 1, 1)], ["t850"])


def test_unknown_variable_raises(local_stores):
    src = ACE2p5ERA5(store="1deg-daily")
    with pytest.raises(KeyError, match="Unknown ACE2.5-ERA5 variable"):
        src([datetime.datetime(2014, 1, 1)], ["not_a_variable"])


def test_unknown_store_raises():
    with pytest.raises(ValueError, match="store must be one of"):
        ACE2p5ERA5(store="2deg-daily")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "store, hours, variables",
    [
        ("1deg-daily", 24, {"t2m": 290.0, "ws10m": 10.0}),
        ("1deg-6hourly", 6, {"tauu": 0.2}),
        ("4deg-daily", 24, {"t2m": 290.0, "tauu": 0.2}),
    ],
)
def test_native_mean_is_fetched_without_reaggregation(
    local_stores, store, hours, variables
):
    src = ACE2p5ERA5(store)
    time = datetime.datetime(2014, 1, 1)
    expected = {f"{name}:mean:{hours}h": value for name, value in variables.items()}
    da = fetch_data(
        src, np.array([time], dtype="datetime64[ns]"), np.array(["sp", *expected])
    )
    statistics = da.attrs["earth2studio_statistics"]
    assert set(statistics) == set(expected)
    for label, value in expected.items():
        np.testing.assert_allclose(da.sel(variable=label).values, value)
        assert statistics[label]["start_offset"] == np.timedelta64(-hours, "h")
        assert statistics[label]["end_offset"] == np.timedelta64(0, "h")
        assert statistics[label]["closed"] == "right"
    with pytest.raises(KeyError, match="Unknown ACE2.5-ERA5"):
        src(time, "t2m:mean:12h")


def test_rate_and_stress_lexicon_names_do_not_change_legacy_ace():
    assert ACELexicon.get_e2s_from_fme("PRATEsfc") == "tp"
    assert ACE2p5ERA5Lexicon.get_e2s_from_fme("PRATEsfc") == "tpf"
    assert (
        ACE2p5ERA5Lexicon.get_e2s_from_fme("eastward_surface_stress") == "tauu:mean:24h"
    )
    assert (
        ACE2p5ERA5Lexicon.get_e2s_from_fme("northward_surface_stress")
        == "tauv:mean:24h"
    )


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
    src = ACE2p5ERA5(store=store)
    mean = "tauu:mean:6h" if store == "1deg-6hourly" else "t2m:mean:24h"
    variables = [
        "sp",
        "t0k",
        "u10m",
        "mtdwswrf",
        "orog",
        "global_mean_co2",
        "tpf",
        mean,
    ]
    da = src([time], variables)
    assert da.shape[0] == 1
    assert da.shape[1] == len(variables)
    assert da.shape[2] == len(src.lat)
    assert da.shape[3] == len(src.lon)
    assert not np.isnan(da.values).any()
