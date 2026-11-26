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
import pathlib
import shutil
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from obstore.store import GCSStore, HTTPStore, S3Store

from earth2studio.data import HRRR, HRRR_FX


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time",
    [
        datetime(year=2022, month=12, day=25),
        [
            datetime(year=2022, month=1, day=1, hour=6),
            datetime(year=2023, month=2, day=3, hour=18),
        ],
    ],
)
@pytest.mark.parametrize("variable", ["t2m", ["u10m", "u100"], ["u1hl", "tp"]])
def test_hrrr_fetch(time, variable):

    ds = HRRR(cache=False)
    data = ds(time, variable)
    shape = data.shape

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(time, datetime):
        time = [time]

    if isinstance(variable, str):
        variable = [variable]

    assert shape[0] == len(time)
    assert shape[1] == len(variable)
    assert shape[2] == 1059
    assert shape[3] == 1799
    assert not np.isnan(data.values).any()
    assert HRRR.available(time[0])
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time,lead_time",
    [
        (datetime(year=2022, month=12, day=25), timedelta(hours=1)),
        (
            datetime(year=2022, month=12, day=25),
            [timedelta(hours=0), timedelta(hours=3)],
        ),
        (
            np.array(
                [np.datetime64("2024-01-01T00:00"), np.datetime64("2024-02-01T00:00")]
            ),
            np.array([np.timedelta64(1, "h")]),
        ),
    ],
)
def test_hrrr_fx_fetch(time, lead_time):
    time = datetime(year=2022, month=12, day=25)
    variable = "tp"
    ds = HRRR_FX(cache=False)
    data = ds(time, lead_time, variable)
    shape = data.shape

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(lead_time, timedelta):
        lead_time = [lead_time]

    if isinstance(time, datetime):
        time = [time]

    assert shape[0] == len(time)
    assert shape[1] == len(lead_time)
    assert shape[2] == len(variable)
    assert shape[3] == 1059
    assert shape[4] == 1799
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


@pytest.mark.timeout(15)
def test_hrrr_init():
    """Test HRRR initialization with different sources and parameters"""
    # Test AWS source
    ds = HRRR(source="aws", cache=True, verbose=True, async_timeout=300)
    assert ds.store is None  # Lazy init
    asyncio.run(ds._async_init())

    assert ds.uri_prefix == "noaa-hrrr-bdp-pds"
    assert isinstance(ds.store, S3Store)
    assert ds.async_timeout == 300

    # Test Google source
    ds = HRRR(source="google", cache=False, verbose=False)
    asyncio.run(ds._async_init())
    assert ds.uri_prefix == "high-resolution-rapid-refresh"
    assert isinstance(ds.store, GCSStore)

    # Test Nomads source
    ds = HRRR(source="nomads")
    asyncio.run(ds._async_init())
    assert ds.uri_prefix == "https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/"
    assert isinstance(ds.store, HTTPStore)

    # Test invalid source
    with pytest.raises(ValueError):
        HRRR(source="invalid_source")

    # Test Azure source (not implemented)
    with pytest.raises(NotImplementedError):
        HRRR(source="azure")


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("2024-01-01T00:00")]),
    ],
)
@pytest.mark.parametrize("variable", [["t2m", "t10hl"]])
@pytest.mark.parametrize("cache", [True, False])
def test_hrrr_cache(time, variable, cache):

    ds = HRRR(cache=cache)
    data = ds(time, variable)
    shape = data.shape

    assert shape[0] == len(time)
    assert shape[1] == len(variable)
    assert shape[2] == 1059
    assert shape[3] == 1799
    assert not np.isnan(data.values).any()
    assert HRRR.available(time[0])
    assert (data.coords["variable"] == np.array(variable)).all()
    # Cahce should be present
    assert pathlib.Path(ds.cache).is_dir() == cache

    # Load from cach or refetch
    data = ds(time, variable[0])
    shape = data.shape

    assert shape[0] == len(time)
    assert shape[1] == 1
    assert shape[2] == 1059
    assert shape[3] == 1799
    assert not np.isnan(data.values).any()
    assert HRRR.available(time[0])
    assert (data.coords["variable"] == np.array(variable[0])).all()

    try:
        shutil.rmtree(ds.cache)
    except FileNotFoundError:
        pass


def test_hrrr_validate_inputs():
    ds = HRRR(cache=False)

    # Test valid time
    valid_time = datetime(year=2022, month=12, day=25, hour=12)
    ds._validate_time([valid_time])  # Should not raise

    # Test invalid hour interval
    invalid_time = datetime(year=2022, month=12, day=25, hour=12, minute=30)
    with pytest.raises(ValueError):
        ds._validate_time([invalid_time])

    # Test time before 2018-07-12 13:00
    old_time = datetime(year=2018, month=7, day=12, hour=12)
    with pytest.raises(ValueError):
        ds._validate_time([old_time])

    # Test invalid variable
    with pytest.raises(KeyError):
        ds(datetime(year=2024, month=12, day=25), "invalid variable")


@pytest.mark.timeout(15)
def test_hrrr_fx_validate_leadtime():
    ds = HRRR_FX(cache=False)
    # Test valid lead times
    times = [datetime(2024, 1, 1)]
    valid_lead_times = [timedelta(hours=1), timedelta(hours=12), timedelta(hours=48)]
    ds._validate_leadtime(times, valid_lead_times)

    # Test invalid lead times
    invalid_lead_times = [
        timedelta(hours=49),  # > 48 hours
        timedelta(hours=-1),  # < 0 hours
        timedelta(hours=1, minutes=30),  # Not hourly
    ]
    for lt in invalid_lead_times:
        with pytest.raises(ValueError):
            ds._validate_leadtime(times, [lt])

    times = [datetime(2024, 1, 1, 1), datetime(2024, 1, 1, 2), datetime(2024, 1, 1, 3)]
    for time0 in times:
        with pytest.raises(ValueError):
            ds._validate_leadtime([time0], [timedelta(hours=19)])


@pytest.mark.timeout(15)
@pytest.mark.parametrize(
    "lead_time",
    [
        timedelta(hours=-1),
        [timedelta(hours=2), timedelta(hours=2, minutes=1)],
        np.array([np.timedelta64(49, "h")]),
    ],
)
def test_hrrr_fx_available(lead_time):
    time = datetime(year=2022, month=12, day=25)
    variable = "t2m"
    with pytest.raises(ValueError):
        ds = HRRR_FX()
        ds(time, lead_time, variable)


# ----------------------------------------------------------------------
# Index parser (offline, no network)
# ----------------------------------------------------------------------


_MOCK_HRRR_IDX = (
    "1:0:d=2024010100:REFC:entire atmosphere:anl:\n"
    "2:375155:d=2024010100:TMP:2 m above ground:anl:\n"
    "3:475155:d=2024010100:HGT:500 mb:anl:\n"
    "4:575155:d=2024010100:UGRD:10 m above ground:anl:\n"
)


@pytest.mark.timeout(10)
def test_hrrr_index_parser(tmp_path):
    # Write a fake .idx file and patch _fetch_remote_file to return it.
    idx_path = tmp_path / "fake.grib2.idx"
    idx_path.write_text(_MOCK_HRRR_IDX)

    ds = HRRR(cache=False)

    async def _fake_fetch(uri):
        return str(idx_path)

    with patch.object(ds, "_fetch_remote_file", side_effect=_fake_fetch):
        table = asyncio.run(ds._fetch_index("dummy-uri"))

    # Last record is dropped (no next line to compute its length from)
    assert len(table) == 3
    assert table["1::REFC::entire atmosphere::anl"] == (0, 375155)
    assert table["2::TMP::2 m above ground::anl"] == (375155, 100000)
    assert table["3::HGT::500 mb::anl"] == (475155, 100000)


@pytest.mark.timeout(10)
def test_hrrr_index_parser_max_byte_size(tmp_path):
    # A record spanning more than MAX_BYTE_SIZE must raise.
    idx_path = tmp_path / "fake.grib2.idx"
    idx_path.write_text(
        "1:0:d=2024010100:REFC:entire atmosphere:anl:\n"
        "2:6000000:d=2024010100:TMP:2 m above ground:anl:\n"
    )

    ds = HRRR(cache=False)

    async def _fake_fetch(uri):
        return str(idx_path)

    with patch.object(ds, "_fetch_remote_file", side_effect=_fake_fetch):
        with pytest.raises(ValueError):
            asyncio.run(ds._fetch_index("dummy-uri"))


# ----------------------------------------------------------------------
# Mock end-to-end (no network, exercises __call__ path)
# ----------------------------------------------------------------------


@pytest.mark.timeout(10)
def test_hrrr_special_variable_lookups():
    fake_index = {
        "84::APCP::surface::0-0 day acc fcst": (100, 10),
        "84::APCP::surface::0-1 hour acc fcst": (110, 10),
        "116::TCDC::entire atmosphere::1 hour fcst": (210, 10),
        "68::WEASD::surface::1 hour fcst": (310, 10),
        "70::SNOD::surface::1 hour fcst": (410, 10),
        "69::SNOWC::surface::1 hour fcst": (510, 10),
    }
    time = datetime(2026, 7, 20)
    analysis = HRRR(cache=False, verbose=False)
    forecast = HRRR_FX(cache=False, verbose=False)
    for ds, lead, variables, expected in [
        (analysis, timedelta(0), ["tp"], [100]),
        (
            forecast,
            timedelta(hours=1),
            ["tp", "tcc", "sd", "sde", "snowc"],
            [110, 210, 310, 410, 510],
        ),
    ]:
        offsets = []

        async def fetch_array(uri, offset, length, modifier):
            offsets.append(offset)
            return np.zeros((1, 1))

        with (
            patch.object(ds, "_fetch_index", new=AsyncMock(return_value=fake_index)),
            patch.object(ds, "fetch_array", new=fetch_array),
        ):
            for v in variables:
                asyncio.run(ds._fetch_sample(time, lead, v))
        assert offsets == expected


@pytest.mark.timeout(15)
def test_hrrr_missing_variable_mock(tmp_path, monkeypatch):
    # If the requested variable is absent from the .idx, the source warns
    # and skips it, so the output slot must remain detectably missing.
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    # Index only has t2m; z500 is missing on purpose.
    partial_index = {"1::TMP::2 m above ground::anl": (0, 65300)}
    fake_grid = np.random.rand(1059, 1799).astype(np.float32) + 1.0

    async def _fake_fetch_index(uri):
        return partial_index

    async def _fake_fetch_remote_file(*args, **kwargs):
        return str(tmp_path / "ignored.grib2")

    ds = HRRR(source="aws", cache=True, verbose=False)
    with (
        patch.object(ds, "_fetch_index", side_effect=_fake_fetch_index),
        patch.object(ds, "_fetch_remote_file", side_effect=_fake_fetch_remote_file),
        patch("earth2studio.data.hrrr.decode_grib_message", return_value=fake_grid),
    ):
        data = ds(datetime(2024, 1, 1), ["t2m", "z500"])

    np.testing.assert_allclose(data.sel(variable="t2m").values[0], fake_grid)
    assert np.isnan(data.sel(variable="z500").values).all()


@pytest.mark.timeout(30)
@pytest.mark.parametrize("source", ["aws", "google"])
def test_hrrr_call_mock(source, mock_statistic_grib):
    ds = HRRR(source=source, cache=True, verbose=True)
    variables = ["t2m", "t2m:mean:3h", "t2m:sum:3h", "t2m:max:3h", "t2m:min:3h"]
    index_calls = mock_statistic_grib(ds)
    data = ds(datetime(2024, 1, 2), variables)
    assert isinstance(ds.store, S3Store if source == "aws" else GCSStore)
    # Window (-3h, 0h] holds the hourly analyses at 22z, 23z and 00z (22..24 h)
    assert data.shape == (1, 5, 2, 2)
    values = [float(data.sel(variable=v).values[0, 0, 0]) for v in variables]
    assert values == [24.0, 23.0, 69.0, 24.0, 22.0]
    assert set(data.attrs["earth2studio_statistics"]) == set(variables[1:])
    # Instantaneous (shared with the window) plus two extra analysis times
    assert len({u for u in index_calls if "wrfsfc" in u}) == 3
    # Windows holding a missing sample propagate NaN
    np.testing.assert_allclose(
        data.values[0, :, 0, 1], [24] + [np.nan] * 4, equal_nan=True
    )
    np.testing.assert_allclose(data.values[0, :, 1, 0], np.nan, equal_nan=True)
    data = ds(datetime(2024, 1, 2), ["t2m", "z500"])
    np.testing.assert_allclose(data.values[0, :, 0, 0], [24, 24 * 9.81])


@pytest.mark.timeout(30)
def test_hrrr_fx_call_mock(mock_statistic_grib):
    fx = HRRR_FX(source="aws", cache=True, verbose=True)
    variables = [
        "t2m",
        "t2m:mean:3h",
        "t2m:sum:+0h:+3h",
        "t2m:max:-2h:+0h",
        "t2m:min:3h",
    ]
    index_calls = mock_statistic_grib(fx)
    data = fx(datetime(2024, 1, 1), [timedelta(hours=6), timedelta(hours=7)], variables)
    with pytest.raises(ValueError, match="lead time"):
        fx(datetime(2024, 1, 1), [timedelta(hours=0)], ["t2m:mean:3h"])
    assert data.shape == (1, 2, 5, 2, 2)
    # lead 6: mean(4,5,6)=5, sum(7,8,9)=24, max(5,6)=6; lead 7 is shifted by 1h
    np.testing.assert_allclose(
        data.values[0, :, :, 0, 0], [[6, 5, 24, 6, 4], [7, 6, 27, 7, 5]]
    )
    assert set(data.attrs["earth2studio_statistics"]) == set(variables[1:])
    # Only leads 4..10 are indexed
    assert len({u for u in index_calls if "wrfsfc" in u}) == 7
    np.testing.assert_allclose(data.values[0, :, 1, 0, 1], np.nan, equal_nan=True)
    data = fx(datetime(2024, 1, 1), [timedelta(0), timedelta(hours=6)], ["t2m", "msl"])
    np.testing.assert_allclose(data.sel(variable="t2m").values[0, :, 0, 0], [0, 6])
    assert np.isnan(data.sel(variable="msl").values).all()


def test_hrrr_shared_index_download(monkeypatch, tmp_path):
    """Concurrent index fetches share one atomic download per cache file."""
    import earth2studio.data.hrrr as hrrr_module

    calls = []

    async def fake_fetch(
        store,
        key,
        cache_dir,
        byte_offset=0,
        byte_length=None,
        cache_key=None,
        chunked=False,
        atomic=False,
    ):
        calls.append((key, byte_offset, atomic))
        await asyncio.sleep(0.01)
        return str(tmp_path / cache_key)

    monkeypatch.setattr(hrrr_module, "obstore_fetch_to_cache", fake_fetch)
    ds = HRRR_FX(source="aws", cache=False, verbose=False)
    ds.store = object()
    uri = ds.uri_prefix + "/hrrr.20240101/conus/hrrr.t00z.wrfsfcf01.grib2.idx"

    async def run():
        return await asyncio.gather(*[ds._fetch_remote_file(uri) for _ in range(8)])

    paths = asyncio.run(run())
    assert len(set(paths)) == 1
    assert len(calls) == 1 and calls[0][2] is True
    assert not ds._inflight_downloads


@pytest.mark.timeout(30)
def test_hrrr_batched_requests(fake_grib_store):
    # Two adjacent records, a large unrequested record, one more
    index = [
        "1:0:d=2024010100:TMP:2 m above ground:anl:",
        "2:100:d=2024010100:UGRD:10 m above ground:anl:",
        "3:200:d=2024010100:OTHER:surface:anl:",
        "4:3000000:d=2024010100:VGRD:10 m above ground:anl:",
        "5:3000100:d=2024010100:HGT:500 mb:anl:",
        "6:3000200:d=2024010100:END:surface:anl:",
    ]
    ds = HRRR(source="aws", cache=True, verbose=False)
    store = fake_grib_store(ds, index)
    time = datetime(2024, 1, 1)
    variable = ["t2m", "u10m", "v10m", "z500"]
    data = ds(time, variable)

    # One index per product (wrfsfc, wrfprs); wrfsfc needs two merged requests
    # for three variables, wrfprs one
    assert len(store.index_gets) == 2
    sfc = sorted(r[1:] for r in store.ranges if "wrfsfc" in r[0])
    prs = sorted(r[1:] for r in store.ranges if "wrfprs" in r[0])
    assert sfc == [(0, 200), (3000000, 3000100)]
    assert prs == [(3000100, 3000200)]
    for name, record in zip(
        variable, [0, 1, 3000000 // 100 % 251, 3000100 // 100 % 251]
    ):
        expected = ds.lexicon[name][1](np.array(float(record)))
        assert np.all(data.sel(variable=name).values == expected)

    # A second call is served from the cache
    store.ranges.clear()
    ds(time, variable)
    assert not store.ranges
