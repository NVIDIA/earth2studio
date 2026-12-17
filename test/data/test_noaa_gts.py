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
import threading
import weakref
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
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


@pytest.fixture
def decoded_batches(tmp_path, monkeypatch):
    path = tmp_path / "bulletin"
    path.touch()

    def install(template, rows):
        batch = pa.RecordBatch.from_pylist(rows)
        message = SimpleNamespace(
            descriptors=[str(template)], offset=0, size_bytes=0, source_message_index=0
        )
        monkeypatch.setattr(
            module.earth2bufr,
            "get_metadata",
            Mock(return_value=SimpleNamespace(messages=[message])),
        )

        @contextmanager
        def opened(selected, strict):
            assert strict and Path(selected).exists()
            yield SimpleNamespace(iter_batches=lambda **kwargs: [batch])

        monkeypatch.setattr(module.earth2bufr, "open_bufr", opened)
        monkeypatch.setattr(
            module, "obstore_fetch_to_cache", AsyncMock(return_value=str(path))
        )
        return path

    return install


def report(**fields):
    return dict(
        B004001=2026,
        B004002=11,
        B004003=25,
        B004004=12,
        B004005=0,
        B005001=40.0,
        B006001=-90.0,
        **fields,
    )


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
def test_noaa_gts_call_mock(tmp_path, monkeypatch, decoded_batches, layout, cache):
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
                {"s3_obj": "wis2-data/incoming/a", "time": "20261125120000Z"},
                {"s3_obj": "wis2-data/incoming/b", "time": "20261125120000Z"},
            ]
        ),
    )
    decoded_batches(
        309052,
        [
            report(
                B001011=station,
                levels=[
                    dict(
                        B004086=0,
                        B008042=1 << 17,
                        B007004=100000.0,
                        B012101=temperature,
                        B013001=0.005,
                        B011003=wind,
                        B011004=0.0,
                    ),
                    dict(
                        B004086=1800,
                        B008042=0,
                        B007004=80000.0,
                        B012101=temperature - 20,
                        B013001=0.003,
                        B011003=wind + 5,
                        B011004=2.0,
                        B005015=drift,
                        B006015=drift,
                    ),
                ],
            )
            for station, temperature, wind, drift in [
                ("01023", 280.0, 10.0, 0.25),
                ("02045", 285.0, 20.0, 0.5),
            ]
        ],
    )
    result = source([TIME, TIME], VARIABLES)
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "test")
    )
    assert isinstance(result, pd.DataFrame)
    assert list(result) == schema.names
    assert result.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in schema]
    assert result.attrs == {"source": source.SOURCE_ID}
    assert len(result) == (18 if layout == "long" else 8)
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
    assert sorted(values) == [260.0, 265.0, 280.0, 285.0]
    assert set(
        zip(temperatures.station, values, temperatures.lat, temperatures.time)
    ) == {
        ("01023", 280.0, 40.0, TIME),
        ("01023", 260.0, 40.25, TIME + timedelta(minutes=30)),
        ("02045", 285.0, 40.0, TIME),
        ("02045", 265.0, 40.5, TIME + timedelta(minutes=30)),
    }
    winds = (
        result[result.variable == "u"]
        if layout == "long"
        else result[result.observation_u.notna()]
    )
    wind_values = winds.observation if layout == "long" else winds.observation_u
    assert set(zip(winds.station, wind_values)) == {
        ("01023", 10.0),
        ("01023", 15.0),
        ("02045", 20.0),
        ("02045", 25.0),
    }
    assert set(temperatures.report_lat) == {40.0}
    assert set(temperatures.report_lon) == {270.0}
    if layout == "wide":
        assert not (result.observation_t.notna() & result.observation_u.notna()).any()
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
        source,
        "_records",
        AsyncMock(
            return_value=[{"s3_obj": "wis2-data/incoming/a", "time": "20261125120000Z"}]
        ),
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


@pytest.mark.parametrize(
    "template,pressure,expected",
    [
        (315009, None, None),
        (315009, 100000.0, 180),
        (307080, None, None),
        (307080, 100000.0, 181),
        (321022, None, None),
    ],
)
def test_noaa_gts_call_mock_types(decoded_batches, template, pressure, expected):
    fields = dict(
        B001087=6200086.0, B010004=pressure, B012101=280.0, B011003=10.0, B011004=2.0
    )
    if template == 321022:
        fields = dict(
            B001087=6200086.0,
            B002003=6,
            levels=[dict(B007007=1000.0, B011003=10.0, B011004=2.0)],
        )
    path = decoded_batches(template, [report(**fields)])
    rows = NOAAGTSObsConv(errors="raise")._decode(path)
    assert rows and all(row["station"] == "6200086" for row in rows)
    assert rows[0]["type"] == expected
    assert rows[-1]["type"] == (expected + 100 if expected is not None else None)
    assert (
        rows[0]["class"]
        == {315009: "SFCSHP", 307080: "ADPSFC", 321022: "PROFLR"}[template]
    )


def test_noaa_gts_call_mock_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    later = TIME + timedelta(days=1)
    source = NOAAGTSObsConv(
        time_tolerance=timedelta(0),
        receipt_tolerance=(timedelta(0), timedelta(hours=1)),
        as_of=later + timedelta(hours=1),
        verbose=False,
    )
    receipts = [later]

    async def records(client, lower, upper):
        return [
            {"s3_obj": f"wis2-data/incoming/{i}", "time": t.strftime("%Y%m%d%H%M%SZ")}
            for i, t in enumerate(receipts)
            if lower <= t <= upper
        ]

    monkeypatch.setattr(source, "_records", records)
    monkeypatch.setattr(
        module, "obstore_fetch_to_cache", AsyncMock(return_value="path")
    )
    monkeypatch.setattr(module, "_digest", Mock(return_value="same"))
    decode = Mock(
        return_value=[
            dict(report_time=TIME, time=TIME, station="A", observation_t=280.0)
        ]
    )
    monkeypatch.setattr(source, "_decode", decode)
    assert source(TIME, "t").empty
    assert source(later, "t").empty
    assert source([TIME, later], "t").empty
    receipts.append(TIME)
    decode.reset_mock()
    assert len(source([TIME, later], "t")) == 1
    decode.assert_called_once()


@pytest.mark.timeout(10)
def test_noaa_gts_cache_cancel_decoder(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    source = NOAAGTSObsConv(cache=False, verbose=False)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    cache_path = Path(source.cache)
    monkeypatch.setattr(
        source,
        "_records",
        AsyncMock(
            return_value=[{"s3_obj": "wis2-data/incoming/a", "time": "20261125120000Z"}]
        ),
    )
    monkeypatch.setattr(
        module, "obstore_fetch_to_cache", AsyncMock(return_value="path")
    )
    monkeypatch.setattr(module, "_digest", Mock(return_value="same"))

    def decode(path):
        entered.set()
        try:
            assert release.wait(3)
            assert cache_path.exists()
            return []
        finally:
            finished.set()

    monkeypatch.setattr(source, "_decode", decode)

    async def run():
        task = asyncio.create_task(source.fetch(TIME, "t"))
        try:
            while not entered.is_set():
                await asyncio.sleep(0.001)
            task.cancel()
            await asyncio.sleep(0.02)
            assert not task.done() and not finished.is_set()
            assert cache_path.exists()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set() and not cache_path.exists()

    asyncio.run(run())


@pytest.mark.parametrize(
    "size,budget,exhausted,seek",
    [
        (1, 1, False, False),
        (50, 1, False, False),
        (51, 2, False, False),
        (51, 2, False, True),
        (100, 1, True, False),
    ],
)
def test_noaa_gts_available_pages(size, budget, exhausted, seek):
    offsets = []
    features = [
        {
            "id": i,
            "properties": {
                "time": (
                    "20261125130000Z" if seek and i < size - 1 else "20261125120000Z"
                ),
                "s3_obj": f"wis2-data/incoming/{i}",
            },
        }
        for i in range(size)
    ]

    class Response:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        async def json(self):
            return {"features": self.features, "numberMatched": size}

    class Client:
        def get(self, url, params):
            response = Response()
            if params["t1t2"] == "IS":
                offsets.append(params["offset"])
                response.features = features[params["offset"] : params["offset"] + 50]
            else:
                response.features = []
            return response

    request = NOAAGTSObsConv(max_pages=budget)._records(
        Client(), pd.Timestamp(TIME), pd.Timestamp(TIME)
    )
    if exhausted:
        with pytest.raises(RuntimeError, match="max_pages"):
            asyncio.run(request)
    else:
        assert len(asyncio.run(request)) == (1 if seek else size)
    assert offsets == ([0, 50 if seek else 40] if size == 51 else [0])


def test_noaa_gts_call_mock_release_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    source = NOAAGTSObsConv(verbose=False, errors="raise")
    monkeypatch.setattr(
        source,
        "_records",
        AsyncMock(
            return_value=[
                {"s3_obj": f"wis2-data/incoming/{i}", "time": "20261125120000Z"}
                for i in range(100)
            ]
        ),
    )

    async def download(store, key, *args, **kwargs):
        return key

    monkeypatch.setattr(module, "obstore_fetch_to_cache", download)
    monkeypatch.setattr(module, "_digest", lambda path: path)
    refs = []

    class Rows(list):
        pass

    def decode(path):
        assert all(ref() is None for ref in refs)
        rows = Rows([dict(report_time=TIME + timedelta(days=2), observation_t=280.0)])
        refs.append(weakref.ref(rows))
        return rows

    monkeypatch.setattr(source, "_decode", decode)
    select, assemble = module._select_rows, source._assemble

    async def run():
        loop_thread = threading.get_ident()

        def check_select(*args):
            assert threading.get_ident() != loop_thread
            return select(*args)

        def check_assemble(*args):
            assert threading.get_ident() != loop_thread
            return assemble(*args)

        monkeypatch.setattr(module, "_select_rows", check_select)
        monkeypatch.setattr(source, "_assemble", check_assemble)
        assert (await source.fetch(TIME, "t")).empty

    asyncio.run(run())
    assert len(refs) == 100 and all(ref() is None for ref in refs)


def test_noaa_gts_call_mock_iuk_discovery(decoded_batches, monkeypatch):
    decoded_batches(
        309052, [report(B001011="91680", levels=[dict(B007004=80000.0, B012101=270.0)])]
    )

    class Response:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        async def json(self):
            return {"features": self.features}

    def get(self, url, params):
        response = Response()
        response.features = (
            [
                {
                    "id": "sounding",
                    "properties": {
                        "s3_obj": "wis2-data/incoming/IUKS",
                        "time": "20261125120000Z",
                    },
                }
            ]
            if params.get("a1a2") == "KS"
            else []
        )
        return response

    monkeypatch.setattr(module.aiohttp.ClientSession, "get", get)
    frame = NOAAGTSObsConv(verbose=False, errors="raise")(TIME, "t")
    assert frame.station.tolist() == ["91680"]
    assert frame.observation_t.tolist() == [270.0]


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
