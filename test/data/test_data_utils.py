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
import os
import weakref
from collections import OrderedDict
from pathlib import Path

import numpy as np
import obstore as obs
import pandas as pd
import pyarrow as pa
import pytest
import torch
import xarray as xr

from earth2studio.data import (
    DataArrayFile,
    DataSource,
    ForecastSource,
    Random,
    RandomDataFrame,
    RegriddedSource,
    datasource_to_file,
    fetch_data,
    fetch_dataframe,
    fetch_dataframes,
    prep_data_array,
)
from earth2studio.data.utils import (
    async_retry,
    cancellable_to_thread,
    coalesce_byte_ranges,
    datasource_cache_root,
    ensure_utc,
    fetch_once,
    gather_settled,
    gather_with_concurrency,
    managed_session,
    map_with_concurrency,
    obstore_fetch_ranges_to_cache,
    obstore_fetch_to_cache,
    obstore_list_prefix,
    obstore_prefetch_ranges_to_cache,
    obstore_read_chunked,
    obstore_read_range,
    obstore_store_from_url,
    obstore_zarr_store,
    plan_statistics,
    prep_data_inputs,
    prep_forecast_inputs,
    reduce_statistics,
)
from earth2studio.grids import (
    BilinearRegridder,
    CurvilinearGrid,
    LatLonGrid,
    NearestRegridder,
)
from earth2studio.utils.coords import E2S_STATISTICS, coord_array
from earth2studio.utils.time_statistics import _TIME_STATISTICS, register_time_statistic


def test_time_statistics_planning_and_reduction():
    # Planning splits plain/statistic variables; reduction streams bounded windows
    times = np.array(["2024-01-02T00", "2024-01-02T06"], dtype="datetime64[ns]")
    plain, stats, attrs = plan_statistics(
        ["t2m", "t2m:mean:12h", "u10m:max:6h", "a::b:c"],
        times,
        np.timedelta64(6, "h"),
        ("mean", "max"),
    )
    assert plain == [(0, "t2m"), (3, "a::b:c")]
    assert [(s.slot, s.base, s.modifier) for s in stats] == [
        (1, "t2m", "mean:12h"),
        (2, "u10m", "max:6h"),
    ]
    # Right-closed window ending at (and including) each target, shape
    # (target, sample)
    assert stats[0].samples.shape == (2, 2)
    assert stats[0].samples[1, 0] == np.datetime64("2024-01-02T00")
    assert stats[0].samples[1, -1] == np.datetime64("2024-01-02T06")
    assert set(attrs[E2S_STATISTICS]) == {"t2m:mean:12h", "u10m:max:6h"}

    # Lead time targets are planned relative to the initialization time and every
    # planned sample is validated once, before anything is fetched
    validated = []
    _, stats, _ = plan_statistics(
        ["t2m:sum:2h"],
        np.array([2, 3], dtype="timedelta64[h]"),
        np.timedelta64(1, "h"),
        ("sum",),
        validate=validated.extend,
    )
    assert np.issubdtype(stats[0].samples.dtype, np.timedelta64)
    assert validated == [datetime.timedelta(hours=h) for h in (1, 2, 3)]

    for variables, message in (
        ([":mean:6h"], "must not be empty"),
        (["t2m:mean:6h", "t2m:mean:6h"], "duplicate"),
        (["t2m:sum:6h"], "not supported"),
    ):
        with pytest.raises(ValueError, match=message):
            plan_statistics(variables, times, np.timedelta64(1, "h"), ("mean",))

    # Statistics reduce transient sample stacks through the registry, so newly
    # registered statistics work, and only one window is alive at a time.
    register_time_statistic("range", lambda a, d: a.max(d) - a.min(d))
    try:
        times = np.array([3, 4], dtype="timedelta64[h]")
        variables = [
            "t2m",
            "t2m:range:240h",
            *(f"t2m:{method}:2h" for method in ("mean", "sum", "min", "max")),
        ]
        plain, stats, _ = plan_statistics(
            variables,
            times,
            np.timedelta64(1, "h"),
            ("mean", "sum", "min", "max", "range"),
        )
        assert plain == [(0, "t2m")]
        out = np.full((2, 6, 2), np.nan)
        refs = []

        async def fetch(coord, base):
            assert base == "t2m"
            field = np.array([coord / np.timedelta64(1, "h"), np.nan])
            refs.append(weakref.ref(field))
            await asyncio.sleep(0)
            return field

        asyncio.run(
            reduce_statistics(out, stats, fetch, async_workers=3, verbose=False)
        )
        assert all(ref() is None for ref in refs)
        np.testing.assert_allclose(out[:, 0], np.nan, equal_nan=True)
        np.testing.assert_allclose(out[:, 1, 0], [239, 239])
        # Window (t-2h, t] of hourly samples
        np.testing.assert_allclose(out[:, 2, 0], [2.5, 3.5])
        np.testing.assert_allclose(out[:, 3, 0], [5, 7])
        np.testing.assert_allclose(out[:, 4, 0], [2, 3])
        np.testing.assert_allclose(out[:, 5, 0], [3, 4])
        # Missing samples propagate: a window holding NaN reduces to NaN
        np.testing.assert_allclose(out[:, 2:, 1], np.nan, equal_nan=True)
    finally:
        _TIME_STATISTICS.pop("range")

    # A failing fetch propagates and leaves no running tasks
    _, stats, _ = plan_statistics(
        ["t2m:mean:24h"],
        np.array([24], dtype="timedelta64[h]"),
        np.timedelta64(1, "h"),
        ("mean",),
    )
    out = np.full((1, 1, 2), np.nan)

    async def run():
        initial = len(asyncio.all_tasks())

        async def fetch(coord, base):
            if coord == np.timedelta64(5, "h"):
                raise OSError("mock fetch failed")
            await asyncio.sleep(0.01)
            return np.zeros(2)

        with pytest.raises(OSError, match="mock fetch failed"):
            await reduce_statistics(out, stats, fetch, async_workers=3, verbose=False)
        assert len(asyncio.all_tasks()) == initial

    asyncio.run(run())
    assert np.isnan(out).all()

    # Bounded worker pool: failure, cancellation and timeout leave nothing running
    asyncio.run(_check_map_with_concurrency())


async def _check_map_with_concurrency():
    requests = list(range(240))
    active = 0
    ready = asyncio.Event()
    initial_tasks = len(asyncio.all_tasks())

    async def failing_fetch(request):
        nonlocal active
        active += 1
        try:
            if active == 3:
                ready.set()
            await ready.wait()
            if request is requests[0]:
                raise OSError("mock fetch failed")
            await asyncio.Event().wait()
        finally:
            active -= 1

    with pytest.raises(OSError, match="mock fetch failed"):
        await map_with_concurrency(
            requests, failing_fetch, async_workers=3, verbose=False
        )
    assert active == 0
    assert len(asyncio.all_tasks()) == initial_tasks

    ready.clear()

    async def waiting_fetch(request):
        nonlocal active
        active += 1
        ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            active -= 1

    operation = asyncio.create_task(
        map_with_concurrency(requests, waiting_fetch, async_workers=3, verbose=False)
    )
    await ready.wait()
    operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await operation
    assert active == 0

    with pytest.raises(asyncio.TimeoutError):
        await map_with_concurrency(
            requests, waiting_fetch, async_workers=3, verbose=False, task_timeout=0.01
        )
    assert active == 0


class _AnalysisSequence:
    def __call__(self, time, variable):
        values = (np.asarray(time) - np.datetime64("2024-01-02")) / np.timedelta64(
            1, "h"
        )
        return xr.DataArray(
            np.broadcast_to(values[:, None, None], (len(time), len(variable), 2)),
            dims=("time", "variable", "x"),
            coords={"time": time, "variable": variable, "x": [0, 1]},
        )


class _ForecastSequence:
    def __call__(self, time, lead_time, variable):
        values = np.asarray(lead_time) / np.timedelta64(1, "h")
        return xr.DataArray(
            np.broadcast_to(
                values[None, :, None, None],
                (len(time), len(lead_time), len(variable), 2),
            ),
            dims=("time", "lead_time", "variable", "x"),
            coords={
                "time": time,
                "lead_time": lead_time,
                "variable": variable,
                "x": [0, 1],
            },
        )


@pytest.fixture
def foo_data_array():
    time0 = datetime.datetime.now()
    return xr.DataArray(
        data=np.random.rand(8, 16, 32),
        dims=["one", "two", "three"],
        coords={
            "one": [time0 + i * datetime.timedelta(hours=6) for i in range(8)],
            "two": [f"{i}" for i in range(16)],
            "three": np.linspace(0, 1, 32),
        },
    )


@pytest.fixture
def equilinear_data_array():
    lat = np.linspace(-90, 90, 13)
    lon = np.linspace(0, 180, 24, endpoint=False)
    data = np.random.rand(2, 1, 13, 24)
    return xr.DataArray(
        data=data,
        dims=["time", "variable", "lat", "lon"],
        coords={
            "time": [np.datetime64("2024-01-01"), np.datetime64("2024-01-02")],
            "variable": ["temp"],
            "lat": lat,
            "lon": lon,
        },
    )


@pytest.fixture
def curvilinear_data_array():
    y, x = np.mgrid[0:10, 0:12]
    lat = 30 + y * 2 + np.sin(x * 0.5) * 0.5
    lon = x * 2 + np.cos(y * 0.5) * 0.5
    data = np.random.rand(2, 1, 10, 12)

    return xr.DataArray(
        data=data,
        dims=["time", "variable", "y", "x"],
        coords={
            "time": [np.datetime64("2024-01-01"), np.datetime64("2024-01-02")],
            "variable": ["temp"],
            "_lat": (["y", "x"], lat),
            "_lon": (["y", "x"], lon),
            "y": np.arange(10),
            "x": np.arange(12),
        },
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="cuda missing"
            ),
        ),
    ],
)
@pytest.mark.parametrize("dims", [["one", "two", "three"], ["three", "one", "two"]])
def test_prep_dataarray(foo_data_array, dims, device):

    data_array = foo_data_array.transpose(*dims)
    out, outc = prep_data_array(data_array, device)

    assert str(out.device) == device
    assert list(outc.keys()) == list(data_array.dims)
    for key in outc.keys():
        assert (outc[key] == np.array(data_array.coords[key])).all()
    assert out.shape == data_array.data.shape


def test_prep_data_array_curvilinear(equilinear_data_array, curvilinear_data_array):
    pytest.importorskip("scipy", reason="scipy not installed")
    # Create another curvilinear grid
    y, x = np.mgrid[0:20, 0:24]
    target_lat = 30 + y * 1 + np.cos(x * 0.3) * 0.3
    target_lon = x * 1 + np.sin(y * 0.3) * 0.3

    target_coords = OrderedDict({"_lat": target_lat, "_lon": target_lon})

    out, coords = prep_data_array(
        curvilinear_data_array, interp_to=target_coords, interp_method="linear"
    )
    # Check output shape matches target grid
    assert out.shape == (2, 1, 20, 24)

    # Check coordinates are transformed correctly
    assert np.array_equal(coords["_lat"], target_lat)
    assert np.array_equal(coords["_lon"], target_lon)

    # Check native curvilinear dims are removed
    assert "y" not in coords
    assert "x" not in coords

    out, coords = prep_data_array(
        equilinear_data_array, interp_to=target_coords, interp_method="linear"
    )

    # Check output shape matches target grid
    assert out.shape == (2, 1, 20, 24)

    # Check coordinates are transformed correctly
    assert np.array_equal(coords["_lat"], target_lat)
    assert np.array_equal(coords["_lon"], target_lon)

    # Check native curvilinear dims are removed
    assert "y" not in coords
    assert "x" not in coords


@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("1993-04-05T00:00")]),
        np.array(
            [
                np.datetime64("1999-10-11T12:00"),
                np.datetime64("2001-06-04T00:00"),
            ]
        ),
    ],
)
@pytest.mark.parametrize(
    "lead_time",
    [
        np.array([np.timedelta64(0, "h")]),
        np.array([np.timedelta64(-6, "h"), np.timedelta64(0, "h")]),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fetch_data(time, lead_time, device):
    variable = np.array(["a", "b", "c"])
    domain = OrderedDict({"lat": np.random.randn(720), "lon": np.random.randn(1440)})
    r = Random(domain)

    if device != "cpu":
        pytest.importorskip("cupy")
    x = fetch_data(r, time, variable, lead_time, device=device)
    coords = x.coords

    assert isinstance(x, xr.DataArray)
    assert np.all(coords["time"] == time)
    assert np.all(coords["lead_time"] == lead_time)
    assert np.all(coords["variable"] == variable)
    assert not np.isnan(x.data).any()


_NATIVE_GRID = LatLonGrid(np.array([10.0, 0.0]), np.arange(0.0, 360.0, 90.0))
_COARSE_GRID = LatLonGrid(np.array([10.0, 0.0]), np.arange(0.0, 360.0, 180.0))


class _CoarseningRegridder:
    """Keep every other longitude of the native grid."""

    source_grid = _NATIVE_GRID
    target_grid = _COARSE_GRID

    def __call__(self, x):
        if x.sizes["lon"] != self.source_grid.shape[1]:
            raise ValueError("Field is not on the source grid")
        return x.isel(lon=slice(None, None, 2))

    def to(self, device):
        return self


class _NativeSource:
    def _field(self, time, variable, lead_time=None):
        time, variable = np.atleast_1d(time), np.atleast_1d(variable)
        dims, coords = ["time", "variable"], {"time": time, "variable": variable}
        if lead_time is not None:
            lead_time = np.atleast_1d(lead_time)
            dims.insert(1, "lead_time")
            coords["lead_time"] = lead_time
        coords |= {"lat": _NATIVE_GRID.latitude, "lon": _NATIVE_GRID.longitude}
        shape = [len(coords[dim]) for dim in dims] + list(_NATIVE_GRID.shape)
        return xr.DataArray(np.ones(shape), dims=(*dims, "lat", "lon"), coords=coords)

    def __call__(self, time, variable):
        return self._field(time, variable)

    async def fetch(self, time, variable):
        return self._field(time, variable)


class _NativeForecastSource(_NativeSource):
    def __call__(self, time, lead_time, variable):
        return self._field(time, variable, lead_time)

    async def fetch(self, time, lead_time, variable):
        return self._field(time, variable, lead_time)


def test_regridded_source():
    time = np.array([np.datetime64("2024-01-01")])
    lead_time = np.array([np.timedelta64(0, "h"), np.timedelta64(6, "h")])
    variable = np.array(["a", "b"])

    analysis = RegriddedSource(_NativeSource(), _CoarseningRegridder())
    assert isinstance(analysis, DataSource)
    for array in (
        analysis(time, variable),
        asyncio.run(analysis.fetch(time, variable=variable)),
    ):
        assert array.dims == ("time", "variable", "lat", "lon")
        np.testing.assert_array_equal(array["lon"], _COARSE_GRID.longitude)

    forecast = RegriddedSource(_NativeForecastSource(), _CoarseningRegridder())
    assert isinstance(forecast, ForecastSource)
    for array in (
        forecast(time, lead_time, variable),
        asyncio.run(forecast.fetch(time, lead_time, variable)),
    ):
        assert array.dims == ("time", "lead_time", "variable", "lat", "lon")
        np.testing.assert_array_equal(array["lead_time"], lead_time)
        np.testing.assert_array_equal(array["lon"], _COARSE_GRID.longitude)

    with pytest.raises(ValueError, match="does not support temporal statistic"):
        fetch_data(analysis, time, np.array(["a:mean:12h", "b"]))


def test_regridded_source_errors():
    with pytest.raises(TypeError, match="Regridder protocol"):
        RegriddedSource(_NativeSource(), lambda x: x)

    class _SyncSource:
        def __call__(self, time, variable):
            return _NativeSource()(time, variable)

    wrapped = RegriddedSource(_SyncSource(), _CoarseningRegridder())
    with pytest.raises(AttributeError, match="async fetch"):
        asyncio.run(wrapped.fetch(np.datetime64("2024-01-01"), "a"))

    # Swapping in a source on another grid fails in the regridder.
    coarse = RegriddedSource(
        RegriddedSource(_NativeSource(), _CoarseningRegridder()),
        _CoarseningRegridder(),
    )
    with pytest.raises(ValueError, match="source grid"):
        coarse(np.datetime64("2024-01-01"), "a")


class _LoggingCoarsener(_CoarseningRegridder):
    def __init__(self, log):
        self.log = log

    def __call__(self, x):
        self.log.append(dict(x.sizes))
        return super().__call__(x)


def test_regridded_source_and_regridder_argument_order():
    time = np.array([np.datetime64("2024-01-01T12")])
    variable = np.array(["a"])

    # A regridded source is an ordinary source: each fetched frame is regridded.
    log = []
    composed = fetch_data(
        RegriddedSource(_NativeSource(), _LoggingCoarsener(log)),
        time,
        variable,
    )
    assert [sizes["time"] for sizes in log] == [1]

    # The regridder argument also regrids the returned field once.
    log.clear()
    argument = fetch_data(
        _NativeSource(),
        time,
        variable,
        regridder=_LoggingCoarsener(log),
    )
    assert [sizes["time"] for sizes in log] == [1]
    xr.testing.assert_allclose(composed, argument)


def test_regridded_source_forwards_device():
    assert RegriddedSource(_NativeSource(), _CoarseningRegridder()).device == (
        torch.device("cpu")
    )

    class _DeviceSource(_NativeSource):
        device = torch.device("cuda", 1)

    wrapped = RegriddedSource(_DeviceSource(), _CoarseningRegridder())
    assert wrapped.device == torch.device("cuda", 1)


def test_regridded_forecast_source_dispatch():
    time = np.array([np.datetime64("2024-01-01")])
    lead_time = np.array([np.timedelta64(0, "h"), np.timedelta64(6, "h")])
    source = RegriddedSource(_NativeForecastSource(), _CoarseningRegridder())
    assert source.is_forecast
    array = fetch_data(source, time, np.array(["a"]), lead_time)
    assert array.dims == ("time", "lead_time", "variable", "lat", "lon")
    np.testing.assert_array_equal(array["lead_time"], lead_time)
    np.testing.assert_array_equal(array["lon"], _COARSE_GRID.longitude)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda missing")
def test_fetch_data_device_aware_source():
    cp = pytest.importorskip("cupy")

    class _DeviceSource(_NativeSource):
        def _field(self, time, variable, lead_time=None):
            array = super()._field(time, variable, lead_time)
            return array.copy(data=cp.asarray(array.data))

    time = np.array([np.datetime64("2024-01-01T12")])
    variable = np.array(["a"])
    for composed in (True, False):
        regridder = BilinearRegridder(_NATIVE_GRID, _COARSE_GRID)
        source = _DeviceSource()
        array = fetch_data(
            RegriddedSource(source, regridder) if composed else source,
            time,
            variable,
            device="cuda:0",
            regridder=None if composed else regridder,
        )
        assert isinstance(array.data, cp.ndarray)
        assert array.data.device.id == 0
        # Tables were cached on the device the field arrived on.
        assert 0 in regridder._devices
        np.testing.assert_allclose(cp.asnumpy(array.data), 1)

    array = fetch_data(
        RegriddedSource(_DeviceSource(), BilinearRegridder(_NATIVE_GRID, _COARSE_GRID)),
        time,
        variable,
        device="cpu",
    )
    assert isinstance(array.data, np.ndarray)


@pytest.mark.parametrize("source", [_AnalysisSequence(), _ForecastSequence()])
def test_fetch_data_time_statistics(source):
    metadata = coord_array(
        ("time", "lead_time", "variable", "x"),
        {
            "lead_time": [np.timedelta64(0, "h")],
            "variable": ["a:mean:24h", "a:max:12h", "b"],
            "x": [0, 1],
        },
        dynamic=("time",),
    )
    with pytest.raises(ValueError, match="does not support temporal statistic"):
        fetch_data(
            source,
            np.array([np.datetime64("2024-01-02")]),
            metadata.coords["variable"].values,
        )


def test_fetch_data_out_of_ns_range():
    """Times outside the datetime64[ns] range must reach the source unwrapped.

    Climate emulators trained on model-year calendars (such as SamudrACE, whose
    CM4 initial conditions are at model year 151-319) fall outside the
    nanosecond-precision range, which numpy wraps silently rather than raising.
    """
    domain = OrderedDict({"lat": np.random.randn(8), "lon": np.random.randn(16)})
    random_source = Random(domain)
    received: list[np.ndarray] = []

    class RecordingSource:
        """Data source that records the times it is asked for."""

        def __call__(self, time, variable):
            """Record the requested times and delegate to a Random source."""
            received.append(np.asarray(time))
            return random_source(time, variable)

    time = np.array([np.datetime64("0311-01-01T00:00:00", "s")])
    variable = np.array(["a"])
    lead_time = np.array([np.timedelta64(0, "h"), np.timedelta64(6, "h")])

    x = fetch_data(RecordingSource(), time, variable, lead_time)
    coords = x.coords

    # The valid times of both lead times arrive in one request
    assert len(received) == 1
    assert received[0][0] == time[0]
    assert received[0][1] == time[0] + np.timedelta64(6, "h")
    assert np.all(coords["time"] == time)
    assert not np.isnan(x.data).any()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="cuda missing"
            ),
        ),
    ],
)
def test_fetch_data_backend(device):

    if device == "cuda:0" and torch.cuda.is_available():
        try:
            import cupy as cp
        except ImportError:
            pytest.skip("cupy not available for CUDA device")

    time = np.array([np.datetime64("1993-04-05T00:00")])
    lead_time = np.array([np.timedelta64(0, "h")])
    variable = np.array(["a", "b", "c"])
    domain = OrderedDict({"lat": np.random.randn(720), "lon": np.random.randn(1440)})
    r = Random(domain)

    da = fetch_data(r, time, variable, lead_time, device=device)

    assert isinstance(da, xr.DataArray)
    assert da.dims == ("time", "lead_time", "variable", "lat", "lon")
    assert np.all(da.coords["time"].values == time)
    assert np.all(da.coords["lead_time"].values == lead_time)
    assert np.all(da.coords["variable"].values == variable)

    if device == "cuda:0" and torch.cuda.is_available():
        assert isinstance(da.data, cp.ndarray)
        assert not cp.all(cp.isnan(da.data))
    else:
        assert isinstance(da.data, np.ndarray)
        assert not np.all(np.isnan(da.data))


@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("1993-04-05T00:00")]),
        np.array(
            [
                np.datetime64("1999-10-11T12:00"),
                np.datetime64("2001-06-04T00:00"),
            ]
        ),
    ],
)
@pytest.mark.parametrize(
    "lead_time",
    [
        np.array([np.timedelta64(0, "h")]),
        np.array([np.timedelta64(-6, "h"), np.timedelta64(0, "h")]),
    ],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="cuda missing"
            ),
        ),
    ],
)
def test_fetch_dataframe(time, lead_time, device):
    variable = np.array(["t2m", "u10m"])
    rdf = RandomDataFrame(n_obs=5)

    # For CUDA, check if cudf is available first
    if device != "cpu":
        try:
            import cudf
        except ImportError:
            pytest.skip("cudf not available for CUDA device")

    result = fetch_dataframe(rdf, time, variable, lead_time=lead_time, device=device)

    # Check return type based on device
    if device == "cpu":
        assert isinstance(result, pd.DataFrame)
        df = result
    else:
        # CUDA device - should return cudf.DataFrame
        import cudf

        assert isinstance(result, cudf.DataFrame)
        df = result.to_pandas()

    # Check that DataFrame has expected columns
    assert "time" in df.columns
    assert "lat" in df.columns
    assert "lon" in df.columns
    assert "observation" in df.columns
    assert "variable" in df.columns

    # Check that variables match
    assert set(df["variable"].unique()).issubset(set(variable))

    # Check that we have data
    assert len(df) > 0
    assert not df.isnull().any().any()


def test_fetch_dataframes():
    time = np.array([np.datetime64("2001-06-04T00:00")])
    requests = {
        "a": (RandomDataFrame(n_obs=5), {"variable": ["t2m"], "lat": None}),
        "b": (RandomDataFrame(n_obs=3), {"variable": ["u10m"], "lon": None}),
    }
    frames = fetch_dataframes(requests, time)
    assert list(frames) == ["a", "b"]
    # The schema's "variable" entry is the request; its other keys are the fields
    assert list(frames["a"].columns) == ["lat"]
    assert list(frames["b"].columns) == ["lon"]
    for frame in frames.values():
        np.testing.assert_array_equal(frame.attrs["request_time"], time)

    frames = fetch_dataframes(list(requests.values()), time)
    assert [list(frame.columns) for frame in frames] == [["lat"], ["lon"]]
    for frame in frames:
        np.testing.assert_array_equal(frame.attrs["request_time"], time)


def test_fetch_dataframe_keeps_source_attrs():
    class _AttrSource(RandomDataFrame):
        def __call__(self, *args, **kwargs):
            df = super().__call__(*args, **kwargs)
            df.attrs["source_attr"] = "kept"
            return df

    time = np.array([np.datetime64("2001-06-04T00:00")])
    lead_time = np.array([np.timedelta64(0, "h")])
    df = fetch_dataframe(_AttrSource(n_obs=5), time, ["t2m"], lead_time=lead_time)
    assert df.attrs["source_attr"] == "kept"
    np.testing.assert_array_equal(df.attrs["request_time"], time)
    np.testing.assert_array_equal(df.attrs["request_lead_time"], lead_time)


@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("1993-04-05T00:00")]),
        np.array(
            [
                np.datetime64("1999-10-11T12:00"),
                np.datetime64("2001-06-04T00:00"),
            ]
        ),
    ],
)
@pytest.mark.parametrize(
    "lead_time",
    [
        np.array([np.timedelta64(0, "h")]),
        np.array([np.timedelta64(-6, "h"), np.timedelta64(0, "h")]),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fetch_data_regridding(time, lead_time, device):
    if device != "cpu":
        pytest.importorskip("cupy")
    variable = np.array(["a", "b", "c"])
    source_grid = LatLonGrid(
        np.linspace(90, -90, 721, endpoint=True), np.linspace(0, 360, 1440)
    )
    r = Random(OrderedDict(lat=source_grid.latitude, lon=source_grid.longitude))

    lat = np.linspace(60, 20, num=256)
    lon = np.linspace(130, 60, num=512)
    targets = (
        LatLonGrid(lat, lon),
        CurvilinearGrid(*np.meshgrid(lat, lon, indexing="ij")),
    )
    for target in targets:
        for regridder in (
            NearestRegridder(source_grid, target),
            BilinearRegridder(source_grid, target),
        ):
            x = fetch_data(
                r, time, variable, lead_time, device=device, regridder=regridder
            )
            assert np.all(x.coords["time"] == time)
            assert np.all(x.coords["lead_time"] == lead_time)
            assert np.all(x.coords["variable"] == variable)
            assert x.dims[-2:] == target.dims
            for name, values in target.coords().items():
                np.testing.assert_array_equal(x.coords[name], values)
            assert not np.isnan(x.data).any()
            assert type(x.data).__module__.split(".")[0] == (
                "numpy" if device == "cpu" else "cupy"
            )


@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("1993-04-05T00:00")]),
        np.array(
            [
                np.datetime64("1999-10-11T12:00"),
                np.datetime64("2001-06-04T00:00"),
            ]
        ),
    ],
)
@pytest.mark.parametrize(
    "lead_time",
    [
        np.array([np.timedelta64(0, "h")]),
        np.array(
            [
                np.timedelta64(-12, "h"),
                np.timedelta64(-6, "h"),
                np.timedelta64(0, "h"),
            ]
        ),
    ],
)
@pytest.mark.parametrize(
    "backend",
    ["netcdf", "zarr"],
)
def test_datasource_to_file(time, lead_time, backend, tmp_path):

    variable = np.array(["a", "b", "c"])
    domain = OrderedDict({"lat": np.random.randn(720), "lon": np.random.randn(1440)})
    ds = Random(domain)

    if backend == "netcdf":
        file_name = str(tmp_path) + "/temp.nc"
    else:
        file_name = str(tmp_path) + "/temp.zarr"
    datasource_to_file(
        file_name,
        ds,
        time=time,
        variable=variable,
        lead_time=lead_time,
        backend=backend,
    )

    # To check attempt to get input data from saved file
    ds = DataArrayFile(file_name)
    # Only the requested times offset by each lead are saved
    assert ds.da.sizes["time"] == len(time) * len(lead_time)
    x = fetch_data(ds, time, variable, lead_time)
    coords = x.coords

    assert np.all(coords["time"] == time)
    assert np.all(coords["lead_time"] == lead_time)
    assert np.all(coords["variable"] == variable)
    assert np.all(coords["lat"] == domain["lat"])
    assert np.all(coords["lon"] == domain["lon"])
    assert not np.isnan(x.data).any()


def test_datasource_cache(tmp_path, monkeypatch):

    # Test with data-specific cache environment variable
    data_cache_path = str(tmp_path / "data_cache")
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", data_cache_path)
    monkeypatch.delenv("EARTH2STUDIO_CACHE", raising=False)
    assert datasource_cache_root() == data_cache_path
    assert os.path.exists(data_cache_path)

    # Test with general cache environment variable (should override if DATA_CACHE not set)
    custom_path = str(tmp_path / "custom_cache")
    monkeypatch.delenv("EARTH2STUDIO_DATA_CACHE", raising=False)
    monkeypatch.setenv("EARTH2STUDIO_CACHE", custom_path)
    assert datasource_cache_root() == custom_path
    assert os.path.exists(custom_path)

    # Test that DATA_CACHE takes precedence over CACHE
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", data_cache_path)
    monkeypatch.setenv("EARTH2STUDIO_CACHE", custom_path)
    assert datasource_cache_root() == data_cache_path

    nonexistent_parent = str(tmp_path / "nonexistent")
    invalid_path = os.path.join(nonexistent_parent, "test")
    monkeypatch.setenv("EARTH2STUDIO_CACHE", invalid_path)

    def mock_makedirs(*args, **kwargs):
        raise OSError("Permission denied")

    with monkeypatch.context() as m:
        # Spoof this to make the directory creation fail
        m.setattr(os, "makedirs", mock_makedirs)
        with pytest.raises(OSError):
            datasource_cache_root()


@pytest.mark.parametrize(
    "time, lead_time, variable",
    [
        (datetime.datetime(2020, 1, 1, 12, 0), datetime.timedelta(hours=6), "t2m"),
        (
            [
                datetime.datetime(2020, 1, 1, 12, 0),
                datetime.datetime(2020, 1, 2, 12, 0),
            ],
            [datetime.timedelta(hours=6), datetime.timedelta(hours=12)],
            ["t2m", "u10m"],
        ),
        (
            np.array(
                [np.datetime64("2020-01-01T12:00"), np.datetime64("2020-01-02T12:00")]
            ),
            np.array([np.timedelta64(6, "h"), np.timedelta64(12, "h")]),
            np.array(["t2m", "u10m", "v10m"]),
        ),
    ],
)
def test_prep_forecast_inputs(time, lead_time, variable):
    time_list, lead_time_list, variable_list = prep_forecast_inputs(
        time, lead_time, variable
    )

    assert isinstance(time_list, list)
    assert all(isinstance(t, datetime.datetime) for t in time_list)

    assert isinstance(lead_time_list, list)
    assert all(isinstance(lt, datetime.timedelta) for lt in lead_time_list)

    assert isinstance(variable_list, list)
    assert all(isinstance(v, str) for v in variable_list)

    # Verify correct lengths
    if isinstance(time, datetime.datetime):
        assert len(time_list) == 1
    elif isinstance(time, list):
        assert len(time_list) == len(time)
    else:  # np.ndarray
        assert len(time_list) == len(time)

    if isinstance(lead_time, datetime.timedelta):
        assert len(lead_time_list) == 1
    elif isinstance(lead_time, list):
        assert len(lead_time_list) == len(lead_time)
    else:  # np.ndarray
        assert len(lead_time_list) == len(lead_time)

    if isinstance(variable, str):
        assert len(variable_list) == 1
    elif isinstance(variable, list):
        assert len(variable_list) == len(variable)
    else:  # np.ndarray
        assert len(variable_list) == len(variable)


@pytest.mark.parametrize(
    "time, variable",
    [
        (datetime.datetime(2020, 1, 1, 12, 0), "t2m"),
        (
            [datetime.datetime(2020, 1, 1), datetime.datetime(2020, 1, 2)],
            ["t2m", "u10m"],
        ),
        (np.datetime64("2020-01-01T12:00"), "t2m"),
        (
            np.array([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")]),
            np.array(["t2m", "u10m"]),
        ),
        (pd.Timestamp("2020-01-01 12:00"), ["t2m"]),
        ([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")], "t2m"),
    ],
)
def test_prep_data_inputs(time, variable):
    time_list, variable_list = prep_data_inputs(time, variable)

    assert isinstance(time_list, list)
    assert all(isinstance(t, datetime.datetime) for t in time_list)
    assert isinstance(variable_list, list)
    assert all(isinstance(v, str) for v in variable_list)


@pytest.mark.parametrize(
    "time",
    [
        datetime.datetime(2020, 1, 1, 12, 0, tzinfo=datetime.timezone.utc),
        datetime.datetime(
            2020, 1, 1, 7, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
        ),
        pd.Timestamp("2020-01-01 12:00", tz="UTC"),
        pd.Timestamp("2020-01-01 07:00", tz="US/Eastern"),
    ],
)
def test_prep_data_inputs_utc_conversion(time):
    time_list, _ = prep_data_inputs(time, "t2m")

    assert len(time_list) == 1
    assert time_list[0].tzinfo is None  # Should be naive UTC
    assert time_list[0].hour == 12  # All should convert to 12:00 UTC


def test_ensure_utc():
    # Naive datetime passes through unchanged
    naive = datetime.datetime(2020, 1, 1, 12, 0)
    assert ensure_utc(naive) == naive
    assert ensure_utc(naive).tzinfo is None

    # UTC-aware converts to naive UTC
    utc_aware = datetime.datetime(2020, 1, 1, 12, 0, tzinfo=datetime.timezone.utc)
    result = ensure_utc(utc_aware)
    assert result == datetime.datetime(2020, 1, 1, 12, 0)
    assert result.tzinfo is None

    # Non-UTC timezone converts correctly
    est = datetime.timezone(datetime.timedelta(hours=-5))
    est_time = datetime.datetime(2020, 1, 1, 7, 0, tzinfo=est)  # 7am EST = 12pm UTC
    result = ensure_utc(est_time)
    assert result == datetime.datetime(2020, 1, 1, 12, 0)
    assert result.tzinfo is None


@pytest.mark.asyncio
async def test_async_retry():
    # Test retry with eventual success
    call_count = 0

    async def fail_then_succeed():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise OSError("transient")
        return "ok"

    result = await async_retry(fail_then_succeed, retries=3, backoff=0.01)
    assert result == "ok"
    assert call_count == 3

    # Test exhausted retries
    async def always_fail():
        raise OSError("permanent")

    with pytest.raises(IOError, match="permanent"):
        await async_retry(always_fail, retries=2, backoff=0.01)


@pytest.mark.asyncio
async def test_gather_with_concurrency():
    async def task(i):
        await asyncio.sleep(0.01)
        return i * 2

    coros = [task(i) for i in range(5)]
    out = await gather_with_concurrency(coros, max_workers=2, verbose=True)
    assert out == [0, 2, 4, 6, 8]


@pytest.mark.asyncio
async def test_gather_with_concurrency_preserves_retries():
    # A gather-level task_timeout must not be layered on top of a retry-level
    # per-attempt timeout: the outer wait_for would cancel the retry loop on
    # the first slow attempt (GOES fetch pattern)
    call_count = 0

    def make_coro():
        async def slow_then_succeed():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                await asyncio.sleep(10)
            return "ok"

        return async_retry(
            slow_then_succeed,
            retries=3,
            backoff=0.01,
            task_timeout=1.0,
            exceptions=(OSError, TimeoutError),
        )

    # Without an outer timeout the first attempt times out and the retry
    # succeeds
    out = await gather_with_concurrency([make_coro()], max_workers=1, verbose=True)
    assert out == ["ok"]
    assert call_count == 2

    # With an outer timeout shorter than the per-attempt timeout, the whole
    # retry loop is cancelled on the first attempt — the layering hazard the
    # GOES fetch path must avoid
    call_count = 0
    with pytest.raises(asyncio.TimeoutError):
        await gather_with_concurrency(
            [make_coro()], max_workers=1, task_timeout=0.2, verbose=True
        )
    assert call_count == 1


@pytest.mark.asyncio
async def test_managed_session():
    class MockFS:
        def __init__(self):
            self.session_closed = False

        async def set_session(self, refresh=False):
            return self

        async def close(self):
            self.session_closed = True

    # Test cleanup on error
    fs = MockFS()
    with pytest.raises(ValueError):
        async with managed_session(fs):
            raise ValueError("error")

    assert fs.session_closed


@pytest.mark.asyncio
async def test_cancellable_to_thread():
    def blocking_func(x, y):
        return x + y

    result = await cancellable_to_thread(blocking_func, 1, 2, timeout=5.0)
    assert result == 3


def test_obstore_store_from_url():
    import obstore.store

    store = obstore_store_from_url("s3://some-bucket")
    assert isinstance(store, obstore.store.S3Store)

    store = obstore_store_from_url("gs://some-bucket")
    assert isinstance(store, obstore.store.GCSStore)

    store = obstore_store_from_url("https://example.com/data")
    assert isinstance(store, obstore.store.HTTPStore)

    with pytest.raises(Exception):
        obstore_store_from_url("notascheme://foo")


@pytest.mark.asyncio
async def test_obstore_list_prefix():
    from obstore.store import MemoryStore

    store = MemoryStore()
    await obs.put_async(store, "pre/a.nc", b"1")
    await obs.put_async(store, "pre/b.txt", b"2")
    await obs.put_async(store, "other/c.nc", b"3")

    # Plain listing, no memoization
    out = await obstore_list_prefix(store, "pre/")
    assert sorted(out) == ["pre/a.nc", "pre/b.txt"]

    # Memoized: a later addition under the prefix is not re-listed
    cache: dict[str, list[str]] = {}
    first = await obstore_list_prefix(store, "pre/", cache=cache)
    await obs.put_async(store, "pre/new.nc", b"4")
    assert await obstore_list_prefix(store, "pre/", cache=cache) == first
    assert "pre/" in cache

    # cacheable=False: result is fresh and never stored
    cache2: dict[str, list[str]] = {}
    out = await obstore_list_prefix(store, "pre/", cache=cache2, cacheable=False)
    assert sorted(out) == ["pre/a.nc", "pre/b.txt", "pre/new.nc"]
    assert cache2 == {}

    # cacheable=False also bypasses a pre-populated cache entry: the prefix
    # is re-listed and the stale entry is left untouched
    cache3: dict[str, list[str]] = {"pre/": ["stale.nc"]}
    out = await obstore_list_prefix(store, "pre/", cache=cache3, cacheable=False)
    assert sorted(out) == ["pre/a.nc", "pre/b.txt", "pre/new.nc"]
    assert cache3 == {"pre/": ["stale.nc"]}


@pytest.mark.asyncio
async def test_obstore_read_range():
    from obstore.store import MemoryStore

    store = MemoryStore()
    payload = bytes(range(32))
    await obs.put_async(store, "some/key", payload)

    # Exact ranged read: offset + length semantics
    out = await obstore_read_range(store, "some/key", byte_offset=5, byte_length=10)
    assert isinstance(out, bytes)
    assert out == payload[5:15]

    # Whole-object read
    out = await obstore_read_range(store, "some/key")
    assert out == payload

    # Read-to-EOF from an offset (GEFS trailing-record case)
    out = await obstore_read_range(store, "some/key", byte_offset=20)
    assert out == payload[20:]

    # Missing keys surface as FileNotFoundError for existing callers
    with pytest.raises(FileNotFoundError):
        await obstore_read_range(store, "missing/key")


@pytest.mark.asyncio
async def test_obstore_fetch_to_cache(tmp_path):
    from hashlib import sha256

    from obstore.store import MemoryStore

    store = MemoryStore()
    payload = bytes(range(64))
    await obs.put_async(store, "some/key", payload)

    # Default cache key scheme: sha256(key + str(byte_offset))
    path = await obstore_fetch_to_cache(
        store, "some/key", str(tmp_path), byte_offset=8, byte_length=16
    )
    expected_name = sha256(("some/key" + str(8)).encode()).hexdigest()
    assert os.path.basename(path) == expected_name
    assert Path(path).read_bytes() == payload[8:24]

    # Explicit cache_key overrides the file name
    path = await obstore_fetch_to_cache(
        store, "some/key", str(tmp_path), byte_offset=0, cache_key="warmcache"
    )
    assert os.path.basename(path) == "warmcache"
    assert Path(path).read_bytes() == payload

    # Second call is a cache hit: mutate the store, expect stale cached bytes
    await obs.put_async(store, "some/key", b"changed")
    path = await obstore_fetch_to_cache(
        store, "some/key", str(tmp_path), byte_offset=0, cache_key="warmcache"
    )
    assert Path(path).read_bytes() == payload

    # Chunked fetches only support whole-object reads
    with pytest.raises(ValueError):
        await obstore_fetch_to_cache(
            store, "some/key", str(tmp_path), byte_offset=8, chunked=True
        )


class _FakeByteRangeStore:
    """Fake obspec store serving head/range requests from an in-memory blob."""

    def __init__(self, blob: bytes):
        self.blob = blob
        self.requested_ranges: list[tuple[int, int]] = []

    async def head_async(self, key):
        return {"size": len(self.blob)}

    async def get_range_async(self, key, *, start, end=None, length=None):
        if end is None:
            end = start + length
        self.requested_ranges.append((start, end))
        return self.blob[start:end]


@pytest.mark.asyncio
async def test_obstore_read_chunked_large():
    """A large object is reassembled exactly from non-overlapping,
    in-order byte ranges that cover [0, size)."""
    chunk_size = 1024 * 1024
    size = 20 * chunk_size + 12345  # not a multiple of chunk_size
    blob = np.random.default_rng(0).integers(0, 256, size, dtype=np.uint8).tobytes()
    store = _FakeByteRangeStore(blob)

    data = await obstore_read_chunked(store, "some/key.h5", chunk_size=chunk_size)

    assert data == blob
    # More than one range GET was issued (chunked path taken)
    assert len(store.requested_ranges) == 21
    # Ranges tile [0, size) exactly: non-overlapping, in-order coverage
    ranges = sorted(store.requested_ranges)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == size
    for (_, prev_end), (next_start, _) in zip(ranges[:-1], ranges[1:]):
        assert next_start == prev_end
    # All but the tail range are exactly chunk_size long
    assert all(end - start == chunk_size for start, end in ranges[:-1])
    assert ranges[-1][1] - ranges[-1][0] == size % chunk_size


@pytest.mark.asyncio
async def test_obstore_read_chunked_small():
    """An object at most chunk_size bytes long uses a single range GET."""
    blob = np.random.default_rng(1).integers(0, 256, 4096, dtype=np.uint8).tobytes()
    store = _FakeByteRangeStore(blob)

    data = await obstore_read_chunked(store, "some/key.h5", chunk_size=1024 * 1024)

    assert data == blob
    assert store.requested_ranges == [(0, len(blob))]


@pytest.mark.asyncio
async def test_obstore_read_chunked_empty_object():
    """A zero-byte object comes back as empty bytes without a range GET,
    which obstore would reject (start == end)."""
    store = _FakeByteRangeStore(b"")

    data = await obstore_read_chunked(store, "some/key.bufr_d")

    assert data == b""
    assert store.requested_ranges == []


@pytest.mark.asyncio
async def test_obstore_read_chunked_default_chunk_size():
    mib = 1024 * 1024
    rng = np.random.default_rng(2)
    small = rng.integers(0, 256, mib // 2, dtype=np.uint8).tobytes()
    store = _FakeByteRangeStore(small)
    assert await obstore_read_chunked(store, "small") == small
    assert store.requested_ranges == [(0, len(small))]

    large = rng.integers(0, 256, 20 * mib + 7, dtype=np.uint8).tobytes()
    store = _FakeByteRangeStore(large)
    assert await obstore_read_chunked(store, "large") == large
    assert len(store.requested_ranges) == 21
    assert all(end - start <= mib for start, end in store.requested_ranges)


@pytest.mark.asyncio
async def test_obstore_read_chunked_hedges_a_stalled_range():
    blob = bytes(range(256)) * 16

    class _StallingStore(_FakeByteRangeStore):
        async def get_range_async(self, key, *, start, end=None, length=None):
            stall = not self.requested_ranges
            data = await super().get_range_async(key, start=start, end=end)
            if stall:
                await asyncio.sleep(30)
            return data

    store = _StallingStore(blob)
    data = await asyncio.wait_for(
        obstore_read_chunked(store, "key", hedge_after=0.05), timeout=5
    )
    assert data == blob
    assert store.requested_ranges == [(0, len(blob)), (0, len(blob))]


@pytest.mark.asyncio
async def test_obstore_read_chunked_hedge_survives_a_failed_original():
    blob = bytes(range(256)) * 16

    class _FailingStore(_FakeByteRangeStore):
        async def get_range_async(self, key, *, start, end=None, length=None):
            fail = not self.requested_ranges
            data = await super().get_range_async(key, start=start, end=end)
            if fail:
                await asyncio.sleep(0.2)
                raise OSError("connection reset")
            await asyncio.sleep(0.5)
            return data

    store = _FailingStore(blob)
    data = await asyncio.wait_for(
        obstore_read_chunked(store, "key", hedge_after=0.05), timeout=5
    )
    assert data == blob


@pytest.mark.asyncio
async def test_obstore_read_chunked_cancel_cancels_both_requests():
    blob = bytes(range(256)) * 16
    cancelled = []

    class _HangingStore(_FakeByteRangeStore):
        async def get_range_async(self, key, *, start, end=None, length=None):
            await super().get_range_async(key, start=start, end=end)
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append((start, end))
                raise

    store = _HangingStore(blob)
    read = asyncio.ensure_future(obstore_read_chunked(store, "key", hedge_after=0.05))
    await asyncio.sleep(0.2)
    assert len(store.requested_ranges) == 2
    read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await read
    await asyncio.sleep(0)
    assert cancelled == [(0, len(blob)), (0, len(blob))]


@pytest.mark.asyncio
async def test_obstore_read_chunked_not_found():
    """Missing objects surface as FileNotFoundError so retry semantics hold."""

    class _MissingStore:
        async def head_async(self, key):
            raise FileNotFoundError(key)

        async def get_range_async(self, key, **kwargs):
            raise AssertionError("should not be reached")

    with pytest.raises(FileNotFoundError):
        await obstore_read_chunked(_MissingStore(), "missing/key.h5")


def test_coalesce_byte_ranges():
    # Touching and overlapping ranges merge without reading unrequested bytes
    assert coalesce_byte_ranges([(10, 5), (0, 10), (12, 8)], max_gap=0) == [(0, 20)]
    # Duplicates count once, a gap larger than max_gap starts a new span
    assert coalesce_byte_ranges([(0, 10), (0, 10), (15, 5)], max_gap=4) == [
        (0, 10),
        (15, 20),
    ]
    assert coalesce_byte_ranges([(0, 10), (15, 5)], max_gap=5) == [(0, 20)]
    # A span never grows beyond max_span, but a single large range is kept whole
    assert coalesce_byte_ranges(
        [(0, 10), (10, 10), (20, 10), (30, 50)], max_gap=0, max_span=20
    ) == [(0, 20), (20, 30), (30, 80)]
    # A range inside the previous span joins it even when the span is full
    assert coalesce_byte_ranges([(0, 30), (5, 5)], max_gap=0, max_span=10) == [(0, 30)]
    # min_spans splits the largest spans again between two ranges
    ranges = [(i * 10, 10) for i in range(8)]
    assert coalesce_byte_ranges(ranges, min_spans=3) == [(0, 20), (20, 40), (40, 80)]
    assert coalesce_byte_ranges(ranges, min_spans=20) == [
        (i * 10, i * 10 + 10) for i in range(8)
    ]
    # A split leaves the bridged gap out and never cuts through a range
    assert coalesce_byte_ranges(
        [(0, 10), (15, 5), (40, 10)], max_gap=20, min_spans=2
    ) == [(0, 20), (40, 50)]
    assert coalesce_byte_ranges([(0, 30), (5, 5), (30, 10)], min_spans=5) == [
        (0, 30),
        (30, 40),
    ]
    assert coalesce_byte_ranges([]) == []
    with pytest.raises(ValueError):
        coalesce_byte_ranges([(0, 0)])
    with pytest.raises(ValueError):
        coalesce_byte_ranges([(-1, 4)])


@pytest.mark.asyncio
async def test_gather_settled():
    finished = []

    async def work(delay, fail=False):
        await asyncio.sleep(delay)
        finished.append(delay)
        if fail:
            raise OSError(f"failed {delay}")
        return delay

    assert await gather_settled(work(0.02), work(0.0)) == [0.02, 0.0]
    finished.clear()
    # The failure is raised only after every awaitable has finished
    with pytest.raises(OSError, match="failed 0.0"):
        await gather_settled(work(0.0, fail=True), work(0.03))
    assert sorted(finished) == [0.0, 0.03]


@pytest.mark.asyncio
async def test_obstore_fetch_ranges_to_cache(tmp_path):
    from hashlib import sha256

    blob = bytes(range(256)) * 4
    store = _FakeByteRangeStore(blob)
    ranges = [(0, 10), (10, 10), (100, 20), (500, 8), (100, 20)]

    paths = await obstore_fetch_ranges_to_cache(
        store, "some/key", ranges, str(tmp_path), max_gap=16
    )
    # Adjacent ranges and the duplicate share requests: three GETs for five ranges
    assert sorted(store.requested_ranges) == [(0, 20), (100, 120), (500, 508)]
    # Same cache file names and contents as obstore_fetch_to_cache
    for path, (offset, length) in zip(paths, ranges):
        name = sha256(("some/key" + str(offset)).encode()).hexdigest()
        assert os.path.basename(path) == name
        assert Path(path).read_bytes() == blob[offset : offset + length]
    assert paths[2] == paths[4]
    assert not list(tmp_path.glob("*.tmp"))

    # Cached ranges are not requested again, only the new one is
    store.requested_ranges.clear()
    await obstore_fetch_ranges_to_cache(
        store, "some/key", ranges + [(600, 4)], str(tmp_path), max_gap=16
    )
    assert store.requested_ranges == [(600, 604)]

    # Explicit cache keys and a gap that reads unrequested bytes in between
    store.requested_ranges.clear()
    paths = await obstore_fetch_ranges_to_cache(
        store,
        "some/key",
        [(700, 4), (720, 4)],
        str(tmp_path),
        cache_keys=["a", "b"],
        max_gap=64,
    )
    assert store.requested_ranges == [(700, 724)]
    assert [os.path.basename(path) for path in paths] == ["a", "b"]
    assert Path(paths[1]).read_bytes() == blob[720:724]

    with pytest.raises(ValueError):
        await obstore_fetch_ranges_to_cache(
            store, "some/key", [(0, 1)], str(tmp_path), cache_keys=["a", "b"]
        )


@pytest.mark.asyncio
async def test_obstore_fetch_ranges_to_cache_failures(tmp_path):
    class _FlakyStore(_FakeByteRangeStore):
        failures = 1

        async def get_range_async(self, key, *, start, end=None, length=None):
            if start == 0 and self.failures:
                self.failures -= 1
                await super().get_range_async(key, start=start, end=end)
                raise ConnectionError("reset")
            if start == 200:
                raise FileNotFoundError(key)
            data = await super().get_range_async(key, start=start, end=end)
            # A truncated reply must not be cached as a complete range
            return data[:-1] if start == 100 else data

    store = _FlakyStore(bytes(300))
    # Transient errors are retried per request
    paths = await obstore_fetch_ranges_to_cache(
        store, "k", [(0, 4)], str(tmp_path), cache_keys=["ok"], retries=1
    )
    assert store.requested_ranges == [(0, 4), (0, 4)]
    assert Path(paths[0]).read_bytes() == bytes(4)

    # Other ranges still land in the cache when one request fails
    with pytest.raises(OSError, match="Short read"):
        await obstore_fetch_ranges_to_cache(
            store,
            "k",
            [(100, 4), (50, 4)],
            str(tmp_path),
            cache_keys=["bad", "good"],
            max_gap=0,
        )
    assert not (tmp_path / "bad").exists()
    assert (tmp_path / "good").read_bytes() == bytes(4)

    # A missing object is not retried
    store.requested_ranges.clear()
    with pytest.raises(FileNotFoundError):
        await obstore_fetch_ranges_to_cache(
            store, "k", [(200, 4)], str(tmp_path), cache_keys=["missing"], retries=3
        )


@pytest.mark.asyncio
async def test_obstore_prefetch_ranges_to_cache_inflight(tmp_path):
    release = asyncio.Event()

    class _SlowStore(_FakeByteRangeStore):
        async def get_range_async(self, key, *, start, end=None, length=None):
            await release.wait()
            return await super().get_range_async(key, start=start, end=end)

    store = _SlowStore(bytes(range(100)))
    inflight: dict[str, asyncio.Future[str]] = {}
    futures = obstore_prefetch_ranges_to_cache(
        store,
        "k",
        [(0, 4), (4, 4), (50, 4)],
        str(tmp_path),
        cache_keys=["a", "b", "c"],
        max_gap=0,
        inflight=inflight,
    )
    assert set(inflight) == {"a", "b", "c"}

    # fetch_once awaits the batched request instead of starting its own
    async def unexpected():
        raise AssertionError("range is already being downloaded")

    waiter = asyncio.ensure_future(fetch_once(inflight, "b", unexpected))
    # A second prefetch of a range in flight shares it and requests only the rest
    again = obstore_prefetch_ranges_to_cache(
        store,
        "k",
        [(4, 4), (60, 4)],
        str(tmp_path),
        cache_keys=["b", "d"],
        max_gap=0,
        inflight=inflight,
    )
    assert again[0] is futures[1]

    release.set()
    assert await waiter == str(tmp_path / "b")
    assert await asyncio.gather(*futures, *again) == [
        str(tmp_path / name) for name in "abcbd"
    ]
    assert sorted(store.requested_ranges) == [(0, 8), (50, 54), (60, 64)]
    assert (tmp_path / "b").read_bytes() == bytes(range(4, 8))
    # Finished downloads leave the in-flight map
    await asyncio.sleep(0)
    assert not inflight


@pytest.mark.asyncio
async def test_obstore_prefetch_ranges_to_cache_cancel_and_error(tmp_path):
    started = asyncio.Event()

    class _HangingStore(_FakeByteRangeStore):
        async def get_range_async(self, key, *, start, end=None, length=None):
            self.requested_ranges.append((start, end))
            started.set()
            await asyncio.sleep(60)

    store = _HangingStore(bytes(100))
    inflight: dict[str, asyncio.Future[str]] = {}
    futures = obstore_prefetch_ranges_to_cache(
        store, "k", [(0, 4), (4, 4)], str(tmp_path), max_gap=0, inflight=inflight
    )
    await started.wait()
    # The request stops once all of its ranges are cancelled
    futures[0].cancel()
    await asyncio.sleep(0.01)
    assert not futures[1].done()
    futures[1].cancel()
    await asyncio.sleep(0.01)
    assert all(future.cancelled() for future in futures) and not inflight
    assert not list(tmp_path.iterdir())

    # A failed request reaches every range it holds, and is not left in flight
    class _BrokenStore(_FakeByteRangeStore):
        async def get_range_async(self, key, *, start, end=None, length=None):
            raise RuntimeError("boom")

    futures = obstore_prefetch_ranges_to_cache(
        _BrokenStore(bytes(100)),
        "k",
        [(0, 4), (4, 4)],
        str(tmp_path),
        max_gap=0,
        inflight=inflight,
    )
    for future in futures:
        with pytest.raises(RuntimeError, match="boom"):
            await future
    await asyncio.sleep(0)
    assert not inflight


@pytest.fixture
def local_zarr_array(tmp_path):
    import zarr

    src = tmp_path / "src.zarr"
    arr = zarr.create_array(
        store=str(src), shape=(8, 8), chunks=(4, 4), dtype="float32"
    )
    arr[:] = np.arange(64, dtype=np.float32).reshape(8, 8)
    return src


def test_obstore_zarr_store(local_zarr_array):
    import zarr

    zstore = obstore_zarr_store(f"file://{local_zarr_array}")
    assert zstore.read_only
    arr = zarr.open(zstore, mode="r")
    assert np.array_equal(arr[:], np.arange(64, dtype=np.float32).reshape(8, 8))


def test_obstore_zarr_store_cache(local_zarr_array, tmp_path):
    import zarr

    cache_dir = tmp_path / "cache"
    url = f"file://{local_zarr_array}"

    zstore = obstore_zarr_store(url, cache_storage=str(cache_dir))
    arr = zarr.open(zstore, mode="r")
    expected = np.arange(64, dtype=np.float32).reshape(8, 8)
    assert np.array_equal(arr[:], expected)

    # Cache populated under a URL-derived sub-directory
    subdirs = list(cache_dir.iterdir())
    assert len(subdirs) == 1
    assert any(subdirs[0].rglob("*"))

    # Chunk reads should now be served from the cache. Metadata (zarr.json)
    # is always refetched by design — so a warm cache sees newly appended
    # data — and must stay on the remote; only the chunk objects are removed.
    for path in local_zarr_array.rglob("*"):
        if path.is_file() and path.name != "zarr.json":
            path.unlink()
    zstore = obstore_zarr_store(url, cache_storage=str(cache_dir))
    arr = zarr.open(zstore, mode="r")
    assert np.array_equal(arr[:], expected)


@pytest.mark.asyncio
async def test_local_caching_store_dedupes_concurrent_fetches(
    local_zarr_array, tmp_path
):
    """Concurrent reads of the same uncached key must hit the backing store
    exactly once (regression guard for the cache-stampede fix)."""
    import zarr
    import zarr.storage
    from zarr.core.buffer import default_buffer_prototype

    from earth2studio.data.utils import LocalCachingStore

    class CountingStore(zarr.storage.WrapperStore):
        def __init__(self, store):
            super().__init__(store)
            self.fetches: dict[str, int] = {}

        async def get(self, key, prototype, byte_range=None):
            self.fetches[key] = self.fetches.get(key, 0) + 1
            await asyncio.sleep(0.01)  # widen the race window
            return await self._store.get(key, prototype, byte_range)

    remote = CountingStore(zarr.storage.LocalStore(str(local_zarr_array)))
    cached = LocalCachingStore(remote, str(tmp_path / "cache"))
    proto = default_buffer_prototype()

    key = "c/0/0"
    await asyncio.gather(*[cached.get(key, proto) for _ in range(16)])
    assert remote.fetches[key] == 1

    # Subsequent read served from cache, no further backing fetch
    assert await cached.get(key, proto) is not None
    assert remote.fetches[key] == 1

    # Lock entries are released after the fill; the dict must not grow with
    # every key ever missed
    assert not cached._fetch_locks


@pytest.mark.asyncio
async def test_local_caching_store_dedupes_across_instances(local_zarr_array, tmp_path):
    """Two store instances sharing a cache directory must de-duplicate
    concurrent fetches of the same key against each other (locks are
    class-level, keyed by cache path)."""
    import zarr
    import zarr.storage
    from zarr.core.buffer import default_buffer_prototype

    from earth2studio.data.utils import LocalCachingStore

    class CountingStore(zarr.storage.WrapperStore):
        def __init__(self, store):
            super().__init__(store)
            self.fetches: dict[str, int] = {}

        async def get(self, key, prototype, byte_range=None):
            self.fetches[key] = self.fetches.get(key, 0) + 1
            await asyncio.sleep(0.01)  # widen the race window
            return await self._store.get(key, prototype, byte_range)

    remote = CountingStore(zarr.storage.LocalStore(str(local_zarr_array)))
    cache_dir = str(tmp_path / "cache")
    cached_a = LocalCachingStore(remote, cache_dir)
    cached_b = LocalCachingStore(remote, cache_dir)
    proto = default_buffer_prototype()

    key = "c/0/0"
    await asyncio.gather(
        *[cached_a.get(key, proto) for _ in range(8)],
        *[cached_b.get(key, proto) for _ in range(8)],
    )
    assert remote.fetches[key] == 1

    # Stores with a different cache directory use different locks and must
    # fetch for themselves
    cached_c = LocalCachingStore(remote, str(tmp_path / "other_cache"))
    assert await cached_c.get(key, proto) is not None
    assert remote.fetches[key] == 2


@pytest.mark.asyncio
async def test_local_caching_store_never_caches_metadata(local_zarr_array, tmp_path):
    """Metadata keys must always refetch so a warm cache does not go blind to
    newly appended data (v2 .z* / .zmetadata and v3 zarr.json)."""
    import zarr
    import zarr.storage
    from zarr.core.buffer import default_buffer_prototype

    from earth2studio.data.utils import LocalCachingStore

    class CountingStore(zarr.storage.WrapperStore):
        def __init__(self, store):
            super().__init__(store)
            self.fetches: dict[str, int] = {}

        async def get(self, key, prototype, byte_range=None):
            self.fetches[key] = self.fetches.get(key, 0) + 1
            return await self._store.get(key, prototype, byte_range)

    remote = CountingStore(zarr.storage.LocalStore(str(local_zarr_array)))
    cached = LocalCachingStore(remote, str(tmp_path / "cache"))
    proto = default_buffer_prototype()

    for meta_key in ("zarr.json", ".zmetadata", "time/.zarray", ".zattrs"):
        await cached.get(meta_key, proto)
        await cached.get(meta_key, proto)
        # Two reads => two backing fetches: never served from cache
        assert remote.fetches.get(meta_key, 0) == 2


@pytest.mark.asyncio
async def test_local_caching_store_survives_cache_write_error(
    local_zarr_array, tmp_path
):
    """A cache-write failure must not fail a read that already succeeded
    against the remote store."""
    import zarr
    import zarr.storage
    from zarr.core.buffer import default_buffer_prototype

    from earth2studio.data.utils import LocalCachingStore

    cached = LocalCachingStore(
        zarr.storage.LocalStore(str(local_zarr_array)), str(tmp_path / "cache")
    )

    async def boom(*args, **kwargs):
        raise OSError("No space left on device")

    cached._cache.set = boom  # simulate a broken/full cache disk
    proto = default_buffer_prototype()

    # Read still returns the remote data despite the cache write blowing up
    assert await cached.get("c/0/0", proto) is not None


@pytest.mark.parametrize("chunked", [False, True])
def test_table_to_dataframe(chunked):
    import pyarrow as pa

    from earth2studio.data.utils import table_to_dataframe

    table = pa.table(
        {
            "satellite": pa.array(["npp", "npp", "n20"], pa.string()),
            "station": pa.array(["A1", "B2", "C3"], pa.string()),
            "lat": pa.array([10.0, 11.0, 12.0], pa.float32()),
            "count": pa.array([1, 2, 3], pa.uint16()),
        }
    )
    if chunked:
        table = pa.concat_tables([table, table])

    # Default: every column Arrow-backed, no dictionary encoding
    df = table_to_dataframe(table)
    assert str(df["lat"].dtype) == "float[pyarrow]"
    assert str(df["count"].dtype) == "uint16[pyarrow]"
    assert str(df["satellite"].dtype) == "string[pyarrow]"

    # Requested string columns are dictionary-encoded with int8 indices;
    # non-string and absent names are ignored rather than raising
    df = table_to_dataframe(
        table, dict_string_columns=("satellite", "lat", "not_a_column")
    )
    assert "dictionary" in str(df["satellite"].dtype)
    assert "int8" in str(df["satellite"].dtype)
    assert str(df["lat"].dtype) == "float[pyarrow]"
    assert str(df["station"].dtype) == "string[pyarrow]"
    assert list(df["satellite"][:3]) == ["npp", "npp", "n20"]
    assert len(df) == (6 if chunked else 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda missing")
def test_fetch_dataframe_arrow_types_to_cudf():
    # Wide observation frames use Arrow types that cuDF cannot ingest from pandas.
    cudf = pytest.importorskip("cudf")

    def source(time, variable, fields=None):
        values = pa.array([[1.0, 2.0], [3.0, None]], type=pa.list_(pa.float32(), 2))
        classes = pa.DictionaryArray.from_arrays(
            pa.array([0, 1], type=pa.int8()), pa.array(["rad", "ADPSFC"])
        )
        frame = pa.table({"observation_x": values, "class": classes}).to_pandas(
            types_mapper=pd.ArrowDtype
        )
        frame.attrs["source"] = "channels"
        return frame

    time = np.array([np.datetime64("2024-01-01T00:00")])
    result = fetch_dataframe(source, time, np.array(["x"]), device="cuda:0")
    assert isinstance(result, cudf.DataFrame)
    assert result.attrs["source"] == "channels"
    values = result["observation_x"].to_arrow().to_pylist()
    assert values == [[1.0, 2.0], [3.0, None]]
    assert result["class"].to_arrow().to_pylist() == ["rad", "ADPSFC"]


def test_fetch_once():
    """Concurrent requests share one download; failures reach every caller."""
    from earth2studio.data.utils import fetch_once

    inflight: dict = {}
    calls = []

    async def download(name, event, fail=False):
        calls.append(name)
        await event.wait()
        if fail:
            raise OSError("download failed")
        return name

    async def concurrent():
        event = asyncio.Event()
        tasks = [
            asyncio.ensure_future(
                fetch_once(inflight, "a", lambda: download("a", event))
            )
            for _ in range(4)
        ]
        await asyncio.sleep(0)
        assert len(inflight) == 1
        # A cancelled caller does not abort the shared download for the others
        tasks[0].cancel()
        await asyncio.sleep(0)
        event.set()
        results = await asyncio.gather(*tasks[1:])
        assert tasks[0].cancelled()
        return results

    assert asyncio.run(concurrent()) == ["a"] * 3
    assert calls == ["a"] and not inflight

    # A failed download raises for every caller, and the next request retries
    async def failing():
        event = asyncio.Event()
        tasks = [
            asyncio.ensure_future(
                fetch_once(inflight, "b", lambda: download("b", event, fail=True))
            )
            for _ in range(3)
        ]
        await asyncio.sleep(0)
        event.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(r, OSError) for r in results)
        assert not inflight
        event = asyncio.Event()
        event.set()
        return await fetch_once(inflight, "b", lambda: download("b", event))

    calls.clear()
    assert asyncio.run(failing()) == "b"
    assert calls == ["b", "b"]

    # A task left pending on another loop is not reused
    calls.clear()
    blocked = asyncio.new_event_loop()
    try:

        async def start_blocked():
            event = asyncio.Event()
            return asyncio.ensure_future(
                fetch_once(inflight, "c", lambda: download("c", event))
            )

        pending = blocked.run_until_complete(start_blocked())
        blocked.run_until_complete(asyncio.sleep(0.01))

        async def other_loop():
            event = asyncio.Event()
            event.set()
            return await fetch_once(inflight, "c", lambda: download("c", event))

        assert asyncio.run(other_loop()) == "c"
        assert calls == ["c", "c"]
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            blocked.run_until_complete(pending)
    finally:
        blocked.close()
