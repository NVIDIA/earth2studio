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
import io
import pathlib
import shutil
from datetime import datetime
from unittest.mock import AsyncMock, patch

import numpy as np
import obstore as obs
import pytest
import xarray as xr
from obstore.store import MemoryStore

from earth2studio.data import NCAR_ERA5
from earth2studio.data.ncar import _read_object_store_dataset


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
@pytest.mark.parametrize("variable", ["sd", ["smlt"]])
def test_ncar_fetch(time, variable):

    ds = NCAR_ERA5(cache=False)
    data = ds(time, variable)
    shape = data.shape

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(time, datetime):
        time = [time]

    assert shape[0] == len(time)
    assert shape[1] == len(variable)
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))
    assert np.array_equal(data.coords["lat"].values, NCAR_ERA5.NCAR_EAR5_LAT)
    assert np.array_equal(data.coords["lon"].values, NCAR_ERA5.NCAR_EAR5_LON)


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("2024-01-01T00:00")]),
    ],
)
@pytest.mark.parametrize("variable", [["sd", "smlt"]])
@pytest.mark.parametrize("cache", [True, False])
def test_ncar_cache(time, variable, cache):

    ds = NCAR_ERA5(cache=cache)
    data = ds(time, variable)
    shape = data.shape

    assert shape[0] == 1
    assert shape[1] == 2
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()
    if cache:
        assert pathlib.Path(ds.cache).is_dir()
    else:
        assert not pathlib.Path(ds.cache).exists()

    # Load from cache or refetch
    data = ds(time, variable[0])
    shape = data.shape

    assert shape[0] == 1
    assert shape[1] == 1
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()

    if cache:
        shutil.rmtree(ds.cache)


@pytest.mark.timeout(15)
@pytest.mark.parametrize(
    "time",
    [
        datetime(year=2021, month=2, day=16, hour=0, minute=3),
        datetime(year=2023, month=1, day=1, hour=13, second=45),
    ],
)
@pytest.mark.parametrize("variable", ["not_available"])
def test_ncar_valid_time(time, variable):
    with pytest.raises(ValueError):
        ds = NCAR_ERA5()
        ds(time, variable)


@pytest.mark.parametrize(
    "time,expected_uri,expected_initial_time,expected_fc_hour",
    [
        # Jan 1 2025 00:00 -> initial_time = Dec 31 2024 18:00, fc_hour = 6
        pytest.param(
            datetime(2025, 1, 1, 0),
            "s3://nsf-ncar-era5/e5.oper.fc.sfc.accumu/202412/e5.oper.fc.sfc.accumu.128_142_lsp.ll025sc.2024121606_2025010106.nc",
            datetime(2024, 12, 31, 18),
            6,
            id="2025-01-01T00",
        ),
        # Dec 31 2024 19:00 -> initial_time = Dec 31 2024 18:00, fc_hour = 1
        pytest.param(
            datetime(2024, 12, 31, 19),
            "s3://nsf-ncar-era5/e5.oper.fc.sfc.accumu/202412/e5.oper.fc.sfc.accumu.128_142_lsp.ll025sc.2024121606_2025010106.nc",
            datetime(2024, 12, 31, 18),
            1,
            id="2024-12-31T19",
        ),
        # Jan 16 2025 06:00 -> initial_time = Jan 15 2025 18:00, fc_hour = 12
        pytest.param(
            datetime(2025, 1, 16, 6),
            "s3://nsf-ncar-era5/e5.oper.fc.sfc.accumu/202501/e5.oper.fc.sfc.accumu.128_142_lsp.ll025sc.2025010106_2025011606.nc",
            datetime(2025, 1, 15, 18),
            12,
            id="2025-01-16T06",
        ),
        # Jan 16 2025 07:00 -> initial_time = Jan 16 2025 06:00, fc_hour = 1
        pytest.param(
            datetime(2025, 1, 16, 7),
            "s3://nsf-ncar-era5/e5.oper.fc.sfc.accumu/202501/e5.oper.fc.sfc.accumu.128_142_lsp.ll025sc.2025011606_2025020106.nc",
            datetime(2025, 1, 16, 6),
            1,
            id="2025-01-16T07",
        ),
        # Feb 16 2025 07:00 -> initial_time = Feb 16 2025 06:00, fc_hour = 1
        pytest.param(
            datetime(2025, 2, 16, 7),
            "s3://nsf-ncar-era5/e5.oper.fc.sfc.accumu/202502/e5.oper.fc.sfc.accumu.128_142_lsp.ll025sc.2025021606_2025030106.nc",
            datetime(2025, 2, 16, 6),
            1,
            id="2025-02-16T07",
        ),
    ],
)
def test_ncar_create_tasks_accumulated(
    time, expected_uri, expected_initial_time, expected_fc_hour
):
    ds = NCAR_ERA5()
    tasks = ds._create_tasks([time], ["lsp"])

    assert len(tasks) == 1
    task = next(iter(tasks.values()))

    assert task.ncar_file_uri == expected_uri
    assert "lsp" in task.ncar_level_indices.values()

    # Check metadata
    time_idx = next(iter(task.ncar_meta.keys()))
    meta = task.ncar_meta[time_idx]
    assert meta["forecast_initial_time"] == expected_initial_time
    assert meta["forecast_hour"] == expected_fc_hour
    assert meta["time"] == np.datetime64(time)


def test_ncar_create_tasks_accumulated_mult():
    # Test with multiple accumulated variables
    times = [
        datetime(2025, 1, 1, 0),
        datetime(2025, 1, 1, 6),
        datetime(2025, 1, 1, 12),
        datetime(2025, 1, 1, 19),
    ]
    variables = ["lsp", "cp"]

    ds = NCAR_ERA5()
    tasks = ds._create_tasks(times, variables)
    # 4 files: 2 for lsp (times 0,1 share file; times 2,3 in separate files)
    #          2 for cp  (same pattern)
    assert len(tasks) == 4

    for task in tasks.values():
        assert len(task.ncar_meta) == 2

    # Verify all times are accounted for
    all_times = set()
    for task in tasks.values():
        for meta in task.ncar_meta.values():
            all_times.add(meta["time"].astype("datetime64[us]").astype(datetime))
    assert all_times == set(times)

    # Verify both variables are in the tasks
    all_vars = set()
    for task in tasks.values():
        all_vars.update(task.ncar_level_indices.values())
    assert all_vars == set(variables)


# ----------------------------------------------------------------------
# Mock end-to-end (no network, exercises __call__ path)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_ncar_cache_cleanup(tmp_path, monkeypatch, asynchronous, cache):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    ds = NCAR_ERA5(cache=cache, verbose=False)
    time = datetime(2024, 1, 1)
    expected = xr.DataArray(
        [1.0],
        dims="time",
        coords={"time": [np.datetime64(time)], "variable": "sd"},
    )
    with (
        patch.object(ds, "_async_init", AsyncMock()),
        patch.object(ds, "fetch_wrapper", AsyncMock(return_value=expected)),
    ):
        result = asyncio.run(ds.fetch(time, "sd")) if asynchronous else ds(time, "sd")
    assert result.item() == 1.0
    assert pathlib.Path(ds.cache).exists() == cache


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("stage", ["init", "fetch"])
def test_ncar_cache_cleanup_on_error(tmp_path, monkeypatch, asynchronous, stage):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    ds = NCAR_ERA5(cache=False, verbose=False)
    error = ValueError("original fetch error")

    async def fail_fetch(task):
        assert pathlib.Path(ds.cache).is_dir()
        (pathlib.Path(ds.cache) / "partial").touch()
        raise error

    with (
        patch.object(
            ds, "_async_init", AsyncMock(side_effect=error if stage == "init" else None)
        ),
        patch.object(ds, "fetch_wrapper", side_effect=fail_fetch),
        pytest.raises(ValueError, match="original fetch error") as caught,
    ):
        if asynchronous:
            asyncio.run(ds.fetch(datetime(2024, 1, 1), "sd"))
        else:
            ds(datetime(2024, 1, 1), "sd")
    assert caught.value is error
    assert not pathlib.Path(ds.cache).exists()


@pytest.mark.parametrize("fail_first", [False, True])
def test_ncar_overlapping_fetch_cleanup(tmp_path, monkeypatch, fail_first):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    ds = NCAR_ERA5(cache=False, verbose=False)
    time = datetime(2024, 1, 1)
    expected = xr.DataArray(
        [1.0], dims="time", coords={"time": [np.datetime64(time)], "variable": "sd"}
    )

    async def exercise():
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0
        cached = pathlib.Path(ds.cache) / "shared"

        async def fetch(task):
            nonlocal calls
            calls += 1
            if calls == 1:
                cached.touch()
                started.set()
                await release.wait()
                assert cached.exists()
            elif fail_first:
                raise ValueError("overlapping request failed")
            return expected

        with (
            patch.object(ds, "_async_init", AsyncMock()),
            patch.object(ds, "fetch_wrapper", side_effect=fetch),
        ):
            pending = asyncio.create_task(ds.fetch(time, "sd"))
            await started.wait()
            try:
                if fail_first:
                    with pytest.raises(ValueError, match="overlapping request failed"):
                        await ds.fetch(time, "sd")
                else:
                    await ds.fetch(time, "sd")
            finally:
                release.set()
                await pending
        assert not cached.parent.exists()

    asyncio.run(exercise())


def _fake_read_dataset(captured: list):
    """Build a fake `_read_object_store_dataset` that returns random fields
    shaped like the real reader output."""

    def _fake_read(store, nc_key, data_variable, time_idx, level_idx, ncar_meta):
        captured.append((nc_key, data_variable, tuple(time_idx), tuple(level_idx)))
        data = np.random.rand(len(time_idx), len(level_idx), 721, 1440).astype(
            np.float32
        )
        return xr.DataArray(
            data,
            dims=["time", "level", "latitude", "longitude"],
            coords={
                "time": np.array(
                    [np.datetime64("2000-01-01")] * len(time_idx),
                    dtype="datetime64[ns]",
                ),
                "level": list(level_idx),
                "latitude": NCAR_ERA5.NCAR_EAR5_LAT,
                "longitude": NCAR_ERA5.NCAR_EAR5_LON,
            },
        )

    return _fake_read


@pytest.mark.timeout(30)
def test_ncar_call_mock_pl(tmp_path, monkeypatch):
    """Exercise the full __call__ path for pressure level variables using a
    mocked object store read."""
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    captured: list = []
    times = [datetime(2024, 1, 1, 0), datetime(2024, 1, 1, 12)]
    ds = NCAR_ERA5(cache=True, verbose=False)
    with (
        patch.object(ds, "_async_init", new=AsyncMock(return_value=None)),
        patch(
            "earth2studio.data.ncar._read_object_store_dataset",
            side_effect=_fake_read_dataset(captured),
        ),
    ):
        # Bypass real store by stubbing it to a truthy sentinel.
        ds.store = object()
        data = ds(times, ["t500", "t850"])

    assert data.shape == (2, 2, 721, 1440)
    assert not np.isnan(data.values).any()
    assert list(data.coords["variable"].values) == ["t500", "t850"]
    assert np.array_equal(data.coords["lat"].values, NCAR_ERA5.NCAR_EAR5_LAT)
    assert np.array_equal(data.coords["lon"].values, NCAR_ERA5.NCAR_EAR5_LON)
    # Both times and levels share a single daily file -> single read with the
    # bucket-relative (no s3:// prefix) key
    assert len(captured) == 1
    nc_key, data_variable, time_idx, level_idx = captured[0]
    assert nc_key.startswith("e5.oper.an.pl/202401/")
    assert data_variable == "T"
    assert time_idx == (0, 12)
    assert len(level_idx) == 2


@pytest.mark.timeout(30)
def test_ncar_call_mock_sfc_accum(tmp_path, monkeypatch):
    """Exercise the full __call__ path mixing surface and accumulated
    variables using a mocked object store read."""
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    captured: list = []
    ds = NCAR_ERA5(cache=True, verbose=False)
    with (
        patch.object(ds, "_async_init", new=AsyncMock(return_value=None)),
        patch(
            "earth2studio.data.ncar._read_object_store_dataset",
            side_effect=_fake_read_dataset(captured),
        ),
    ):
        ds.store = object()
        data = ds(datetime(2024, 1, 1, 6), ["t2m", "lsp"])

    assert data.shape == (1, 2, 721, 1440)
    assert not np.isnan(data.values).any()
    assert list(data.coords["variable"].values) == ["t2m", "lsp"]
    # One monthly surface file + one bi-monthly accumulation file
    assert len(captured) == 2
    keys = sorted(k for k, *_ in captured)
    assert keys[0].startswith("e5.oper.an.sfc/202401/")
    assert keys[1].startswith("e5.oper.fc.sfc.accumu/202312/")


# ----------------------------------------------------------------------
# Object store NetCDF reader (offline, in-memory store)
# ----------------------------------------------------------------------


def _put_netcdf(store, key: str, ds: xr.Dataset) -> None:
    buffer = io.BytesIO()
    ds.to_netcdf(buffer, engine="h5netcdf")
    obs.put(store, key, buffer.getvalue())


def _make_dataset(variable: str, with_level: bool) -> xr.Dataset:
    dims = ["time", "latitude", "longitude"]
    shape = [4, 5, 6]
    coords = {
        "time": np.array(
            [np.datetime64("2024-01-01T00") + np.timedelta64(i, "h") for i in range(4)]
        ),
        "latitude": np.linspace(90, -90, 5),
        "longitude": np.linspace(0, 359, 6),
    }
    if with_level:
        dims.insert(1, "level")
        shape.insert(1, 3)
        coords["level"] = np.array([1000.0, 850.0, 500.0])
    data = np.random.rand(*shape).astype(np.float32)
    return xr.Dataset({variable: (dims, data)}, coords=coords)


@pytest.mark.timeout(30)
def test_ncar_read_object_store_dataset_pl():
    store = MemoryStore()
    key = (
        "e5.oper.an.pl/202401/e5.oper.an.pl.128_130_t.ll025sc.2024010100_2024010123.nc"
    )
    _put_netcdf(store, key, _make_dataset("T", with_level=True))

    da = _read_object_store_dataset(store, key, "T", [1, 3], [0, 2], {})
    assert da.shape == (2, 2, 5, 6)
    assert list(da.dims) == ["time", "level", "latitude", "longitude"]


@pytest.mark.timeout(30)
def test_ncar_read_object_store_dataset_sfc_var_prefix():
    # Surface files sometimes have VAR_ prepended to the data variable
    store = MemoryStore()
    key = "e5.oper.an.sfc/202401/e5.oper.an.sfc.128_167_2t.ll025sc.2024010100_2024013123.nc"
    _put_netcdf(store, key, _make_dataset("VAR_2T", with_level=False))

    da = _read_object_store_dataset(store, key, "2T", [0, 2], [0], {})
    # Level dim of size 1 is inserted for surface products
    assert da.shape == (2, 1, 5, 6)


@pytest.mark.timeout(30)
def test_ncar_read_object_store_dataset_errors():
    store = MemoryStore()
    key = "e5.oper.an.sfc/202401/e5.oper.an.sfc.128_167_2t.ll025sc.2024010100_2024013123.nc"
    _put_netcdf(store, key, _make_dataset("VAR_2T", with_level=False))

    # Missing data variable in the file
    with pytest.raises(ValueError):
        _read_object_store_dataset(store, key, "SD", [0], [0], {})

    # Unknown product type
    bad_key = "e5.unknown/202401/file.nc"
    _put_netcdf(store, bad_key, _make_dataset("VAR_2T", with_level=False))
    with pytest.raises(ValueError):
        _read_object_store_dataset(store, bad_key, "2T", [0], [0], {})

    # Missing object
    with pytest.raises(FileNotFoundError):
        _read_object_store_dataset(store, "e5.oper.an.sfc/nope.nc", "2T", [0], [0], {})


def test_ncar_block_reader_parallel_blocks(monkeypatch):
    import obstore as obs
    from obstore.store import MemoryStore

    from earth2studio.data import ncar
    from earth2studio.data.ncar import _ObstoreBlockCachedIO

    data = bytes(np.random.default_rng(0).integers(0, 256, 1000, dtype=np.uint8))
    store = MemoryStore()
    obs.put(store, "file.nc", data)
    reader = _ObstoreBlockCachedIO(
        store,
        "file.nc",
        len(data),
        block_size=64,
        max_blocks=4,
        max_parallel=3,
        small_block_size=16,
    )
    # Byte ranges requested from the store
    requests = []
    get_range = obs.get_range

    def counting_get_range(store, key, start, end):
        requests.append((start, end))
        return get_range(store, key, start=start, end=end)

    monkeypatch.setattr(ncar.obs, "get_range", counting_get_range)

    def blocks(size):
        return sorted(start // size for start, end in requests if end - start == size)

    # A read over several blocks fetches each block once
    reader.seek(100)
    assert reader.read(200) == data[100:300]
    assert blocks(64) == [1, 2, 3, 4] and reader.tell() == 300
    # Cached blocks are not fetched again, a single missing block is
    reader.seek(250)
    assert reader.read(100) == data[250:350]
    assert blocks(64) == [1, 2, 3, 4, 5]
    # A read larger than the block cache still returns every byte
    reader.seek(0)
    assert reader.read() == data
    reader.seek(990)
    assert reader.read(100) == data[990:] and reader.read(10) == b""
    # Small reads outside of the cached blocks do not fetch full blocks, and
    # their small blocks are fetched once
    requests.clear()
    reader.seek(500)
    assert reader.read(10) == data[500:510]
    reader.seek(505)
    assert reader.read(16) == data[505:521]
    reader.seek(500)
    assert reader.read(10) == data[500:510]
    assert blocks(64) == [] and blocks(16) == [31, 32]
    # Prefetched byte ranges are served without further requests
    reader.prefetch([(645, 10), (130, 70), (0, 0)])
    assert blocks(64) == [2, 3, 10]
    reader.seek(130)
    assert reader.read(70) == data[130:200]
    reader.seek(645)
    assert reader.read(10) == data[645:655]
    assert len(requests) == 5
    reader.close()
    assert reader._pool is None


def test_ncar_prefetch_time_chunks(tmp_path):
    from earth2studio.data.ncar import _ObstoreBlockCachedIO, _time_chunk_ranges

    values = np.random.default_rng(1).random((4, 8, 16)).astype(np.float32)
    path = tmp_path / "file.nc"
    xr.Dataset({"VAR_2T": (("time", "latitude", "longitude"), values)}).to_netcdf(
        path,
        engine="h5netcdf",
        encoding={"VAR_2T": {"chunksizes": (2, 4, 8), "zlib": True}},
    )
    data = path.read_bytes()
    store = MemoryStore()
    obs.put(store, "file.nc", data)
    reader = _ObstoreBlockCachedIO(
        store, "file.nc", len(data), block_size=128, max_blocks=64, small_block_size=32
    )
    # The four chunks of the third time step are fetched ahead of the read
    ranges = _time_chunk_ranges(reader, "2T", [2, 3, 0], [])
    assert list(ranges) == [2, 3, 0] and len(ranges[2]) == 4
    assert ranges[2] == ranges[3] and ranges[2] != ranges[0]
    reader.prefetch(ranges[2])
    assert any(
        index in reader._data
        for offset, length in ranges[2]
        for index in reader._data.indices(offset, length)
    )
    with xr.open_dataset(reader, engine="h5netcdf", cache=False) as ds:
        assert np.array_equal(ds["VAR_2T"].isel(time=[2]).values, values[[2]])
    # Unknown variables are skipped, the read itself reports them
    assert _time_chunk_ranges(reader, "nope", [0], []) == {}


def test_ncar_prefetch_requested_levels(tmp_path):
    from earth2studio.data.ncar import _ObstoreBlockCachedIO, _time_chunk_ranges

    # Pressure level array with one level per chunk, two chunks per level
    values = np.random.default_rng(2).random((2, 6, 8, 16)).astype(np.float32)
    path = tmp_path / "file.nc"
    dims = ("time", "level", "latitude", "longitude")
    xr.Dataset({"T": (dims, values)}).to_netcdf(
        path, engine="h5netcdf", encoding={"T": {"chunksizes": (1, 1, 8, 8)}}
    )
    data = path.read_bytes()
    store = MemoryStore()
    obs.put(store, "file.nc", data)
    reader = _ObstoreBlockCachedIO(
        store, "file.nc", len(data), block_size=128, max_blocks=64, small_block_size=32
    )
    # Only the chunks of the requested levels are located, not all six levels
    one = _time_chunk_ranges(reader, "T", [1], [3])[1]
    two = _time_chunk_ranges(reader, "T", [1], [5, 0])[1]
    assert len(one) == 2 and len(two) == 4 and not set(one) & set(two)
    # and they hold exactly the values of that level
    (offset, length), _ = sorted(one)
    chunk = np.frombuffer(data[offset : offset + length], dtype=np.float32)
    np.testing.assert_array_equal(chunk.reshape(8, 8), values[1, 3, :, :8])
