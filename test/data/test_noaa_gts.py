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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import earth2studio.data.noaa_gts as module
from earth2studio.data import NOAAGTSObsConv
from earth2studio.data.utils_ncep import _conv_stream_schema

TIME = datetime(2026, 11, 25, 12)
LIVE_TIME = datetime.now(timezone.utc) - timedelta(hours=1)
VARIABLES = ["t", "q", "u", "v", "pres"]


@pytest.fixture
def bulletin(tmp_path, request):
    import eccodes as ec

    template, compressed = request.param
    path = tmp_path / "observations.bufr"
    handle = ec.codes_bufr_new_from_samples("BUFR4")
    try:
        ec.codes_set(handle, "masterTablesVersionNumber", 39)
        ec.codes_set(handle, "compressedData", int(compressed))
        ec.codes_set(handle, "numberOfSubsets", 2)
        if template == 309052:
            ec.codes_set_array(
                handle, "inputExtendedDelayedDescriptorReplicationFactor", [2, 2]
            )
            ec.codes_set_array(
                handle, "inputDelayedDescriptorReplicationFactor", [0, 0]
            )
        ec.codes_set_array(handle, "unexpandedDescriptors", [template])
        ec.codes_set(handle, "unpack", 1)
        values = {
            "year": [2026, 2026],
            "month": [11, 11],
            "day": [25, 25],
            "hour": [12, 12],
            "minute": [0, 0],
            "latitude": [40.0, 50.0],
            "longitude": [-90.0, 20.0],
            "blockNumber": [1, 2],
            "stationNumber": [23, 45],
            "heightOfStationGroundAboveMeanSeaLevel": [100.0, 200.0],
            "airTemperature": [280.0, 285.0],
            "dewpointTemperature": [275.0, 278.0],
            "windSpeed": [10.0, 15.0],
            "windDirection": [270, 180],
            "nonCoordinatePressure": [100000.0, 99000.0],
            "pressure": [100000.0, 99000.0],
            "extendedVerticalSoundingSignificance": [1 << 17, 1 << 17],
            "timePeriod": [0, 0],
            "latitudeDisplacement": [0.0, 0.0],
            "longitudeDisplacement": [0.0, 0.0],
        }
        iterator = ec.codes_bufr_keys_iterator_new(handle)
        keys = []
        try:
            while ec.codes_bufr_keys_iterator_next(iterator):
                keys.append(ec.codes_bufr_keys_iterator_get_name(iterator))
        finally:
            ec.codes_bufr_keys_iterator_delete(iterator)
        subset = -1
        occurrences = {}
        for key in keys:
            if key == "subsetNumber":
                subset += 1
                occurrences.clear()
            name = key.split("#")[-1]
            if name not in values:
                continue
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            pair = values[name]
            if template == 309052 and occurrence == 1:
                pair = {
                    "pressure": [80000.0, 70000.0],
                    "airTemperature": [260.0, 265.0],
                    "dewpointTemperature": [255.0, 258.0],
                    "timePeriod": [1200, 1800],
                    "latitudeDisplacement": [0.25, 0.5],
                    "extendedVerticalSoundingSignificance": [0, 0],
                }.get(name, pair)
            ec.codes_set_array(handle, key, pair if compressed else [pair[subset]])
        ec.codes_set(handle, "pack", 1)
        path.write_bytes(ec.codes_get_message(handle))
    finally:
        ec.codes_release(handle)
    return path, template


@pytest.mark.live(timeout=1800)
@pytest.mark.parametrize("variable", ["t", VARIABLES])
def test_noaa_gts_fetch(variable):
    source = NOAAGTSObsConv(
        layout="long",
        time_tolerance=timedelta(minutes=15),
        receipt_tolerance=(timedelta(hours=-1), timedelta(hours=2)),
        cache=False,
        async_timeout=1800,
    )
    result = source(LIVE_TIME, variable)
    assert isinstance(result, pd.DataFrame)
    assert list(result) == source.SCHEMA.names
    assert not result.empty
    assert set(result.variable) == set(
        [variable] if isinstance(variable, str) else variable
    )
    assert result.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in source.SCHEMA]
    assert result.lat.between(-90, 90).all()
    assert ((result.lon >= 0) & (result.lon < 360)).all()


@pytest.mark.live(timeout=1800)
@pytest.mark.parametrize("cache", [False, True])
def test_noaa_gts_cache(tmp_path, monkeypatch, cache):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    source = NOAAGTSObsConv(
        cache=cache,
        as_of=LIVE_TIME + timedelta(hours=1),
        async_timeout=1800,
        receipt_tolerance=(timedelta(minutes=-10), timedelta(minutes=30)),
    )
    cache_path = Path(source.cache)
    records = source._records
    snapshot = []

    async def frozen_records(*args):
        if not snapshot:
            snapshot.extend(await records(*args))
        return snapshot

    monkeypatch.setattr(source, "_records", frozen_records)
    first = source(LIVE_TIME, "t")
    assert not first.empty
    assert cache_path.is_dir() == cache
    second = source(LIVE_TIME, "t")
    pd.testing.assert_frame_equal(
        first.sort_values(list(first)).reset_index(drop=True),
        second.sort_values(list(second)).reset_index(drop=True),
    )
    assert cache_path.is_dir() == cache


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "bulletin",
    [(307080, False), (307080, True), (309052, False), (309052, True)],
    indirect=True,
)
@pytest.mark.parametrize("layout,cache", [("long", False), ("wide", True)])
def test_noaa_gts_call_mock(bulletin, tmp_path, monkeypatch, layout, cache):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path / "cache"))
    path, template = bulletin
    source = NOAAGTSObsConv(
        **({"layout": "long"} if layout == "long" else {}),
        cache=cache,
        as_of=TIME,
        verbose=False,
        errors="raise",
    )
    cache_path = Path(source.cache)
    monkeypatch.setattr(
        source,
        "_records",
        AsyncMock(
            return_value=[
                {"s3_obj": "wis2-data/incoming/a"},
                {"s3_obj": "wis2-data/incoming/b"},
            ]
        ),
    )
    monkeypatch.setattr(
        module, "obstore_fetch_to_cache", AsyncMock(return_value=str(path))
    )
    result = source([TIME, TIME], VARIABLES)
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "test")
    )
    assert isinstance(result, pd.DataFrame)
    assert list(result) == schema.names
    assert result.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in schema]
    assert result.attrs == {"source": source.SOURCE_ID}
    assert len(result) == (
        (10 if layout == "long" else 4)
        if template == 307080
        else (18 if layout == "long" else 8)
    )
    assert set(result.station) == {"01023", "02045"}
    assert result.cycle_time.isna().all() and result.pressure_quality.isna().all()
    if layout == "long":
        temperatures = result[result.variable == "t"]
        assert result.quality.isna().all()
        assert set(result.variable) == set(VARIABLES)
        values = temperatures.observation.tolist()
    else:
        temperatures = result[result.observation_t.notna()]
        assert result.quality_t.isna().all()
        values = temperatures.observation_t.tolist()
    assert sorted(values) == (
        [280.0, 285.0] if template == 307080 else [260.0, 265.0, 280.0, 285.0]
    )
    assert set(temperatures.report_lat) == {40.0, 50.0}
    assert set(temperatures.report_lon) == {270.0, 20.0}
    if template == 309052:
        assert set(temperatures.lat) == {40.0, 40.25, 50.0, 50.5}
        assert max(temperatures.time) == TIME + timedelta(minutes=30)
    assert cache_path.exists() == cache
    pd.testing.assert_frame_equal(asyncio.run(source.fetch(TIME, VARIABLES)), result)
    selected = source(TIME, VARIABLES, fields=["time", "lat"])
    pd.testing.assert_frame_equal(selected, result[["time", "lat"]])
    empty = source(TIME + timedelta(hours=2), VARIABLES)
    assert empty.empty and empty.dtypes.tolist() == result.dtypes.tolist()


@pytest.mark.timeout(15)
def test_noaa_gts_exceptions(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    source = NOAAGTSObsConv(cache=False, verbose=False)
    cache_path = Path(source.cache)
    for variables, error in [
        ("gps", KeyError),
        (["t", "t"], ValueError),
        ([], ValueError),
    ]:
        with pytest.raises(error):
            source([], variables)
    for fields, error in [
        ("unknown", KeyError),
        (["time", "time"], ValueError),
        (pa.schema([("pres", pa.string())]), TypeError),
    ]:
        with pytest.raises(error):
            source([], "t", fields)
    for kwargs in [
        {"time_tolerance": timedelta(minutes=-1)},
        {"receipt_tolerance": np.timedelta64("NaT")},
        {"errors": "bad"},
        {"max_pages": 0},
        {"async_workers": 0},
        {"decode_workers": False},
        {"layout": "bad"},
        {"as_of": pd.NaT},
        {"index_timeout": 0},
        {"async_timeout": float("nan")},
        {"retries": -1},
    ]:
        with pytest.raises(ValueError):
            NOAAGTSObsConv(**kwargs)
    with pytest.raises(ValueError):
        source(pd.NaT, "t")
    monkeypatch.setattr(
        source, "_records", AsyncMock(return_value=[{"s3_obj": "wis2-data/incoming/a"}])
    )
    monkeypatch.setattr(
        module,
        "obstore_fetch_to_cache",
        AsyncMock(side_effect=OSError("download failed")),
    )
    with pytest.warns(RuntimeWarning, match="download failed"):
        assert source(TIME, "t").empty
    source.errors = "raise"
    with pytest.raises(OSError, match="download failed"):
        asyncio.run(source.fetch(TIME, "t"))
    assert not cache_path.exists()


@pytest.mark.timeout(15)
def test_noaa_gts_available(monkeypatch):
    records = AsyncMock(return_value=[{"s3_obj": "candidate"}])
    monkeypatch.setattr(NOAAGTSObsConv, "_records", records)
    assert NOAAGTSObsConv.available(TIME)
    assert records.call_args.args[1:] == (
        TIME - timedelta(minutes=10),
        TIME + timedelta(minutes=10),
    )
    records.return_value = []
    assert not NOAAGTSObsConv.available(np.datetime64(TIME))
