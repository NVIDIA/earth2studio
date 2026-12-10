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
from unittest.mock import AsyncMock, Mock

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
@pytest.mark.parametrize("layout,cache", [("long", False), ("wide", True)])
def test_noaa_gts_call_mock(tmp_path, monkeypatch, layout, cache):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path / "cache"))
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
        module, "obstore_fetch_to_cache", AsyncMock(return_value="bulletin")
    )
    monkeypatch.setattr(module, "_digest", Mock(return_value="digest"))
    rows = [
        {
            "time": TIME,
            "report_time": TIME,
            "station": station,
            "lat": lat,
            "lon": lon,
            "report_lat": lat,
            "report_lon": lon,
            "pres": 100000.0,
            "observation_t": temperature,
            "observation_q": 0.005,
            "observation_u": 10.0,
            "observation_v": 0.0,
            "observation_pres": 100000.0,
        }
        for station, lat, lon, temperature in [
            ("01023", 40.0, 270.0, 280.0),
            ("02045", 50.0, 20.0, 285.0),
        ]
    ]
    monkeypatch.setattr(source, "_decode", Mock(return_value=rows))
    result = source([TIME, TIME], VARIABLES)
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "test")
    )
    assert isinstance(result, pd.DataFrame)
    assert list(result) == schema.names
    assert result.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in schema]
    assert result.attrs == {"source": source.SOURCE_ID}
    assert len(result) == (10 if layout == "long" else 2)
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
    assert sorted(values) == [280.0, 285.0]
    assert set(temperatures.report_lat) == {40.0, 50.0}
    assert set(temperatures.report_lon) == {270.0, 20.0}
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
