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
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import earth2studio.data.noaa_gts as module
from earth2studio.data.noaa_gts import NOAAGTSObsConv, _pressure, _subset, _values
from earth2studio.data.utils_ncep import _conv_stream_schema

TIME = datetime(2026, 11, 25, 12)
VARIABLES = ["u", "v", "q", "t", "pres"]


@pytest.fixture
def ec():
    return pytest.importorskip("eccodes")


def make_bufr(ec, path, template=307096):
    h = ec.codes_bufr_new_from_samples("BUFR4")
    try:
        ec.codes_set(h, "masterTablesVersionNumber", 39)
        if template == 307096:
            ec.codes_set_array(
                h, "inputShortDelayedDescriptorReplicationFactor", [1] * 17
            )
            ec.codes_set_array(h, "inputDelayedDescriptorReplicationFactor", [1, 1])
        if template == 309052:
            ec.codes_set_array(
                h, "inputExtendedDelayedDescriptorReplicationFactor", [3]
            )
            ec.codes_set_array(h, "inputDelayedDescriptorReplicationFactor", [1])
        ec.codes_set_array(h, "unexpandedDescriptors", [template])
        ec.codes_set(h, "unpack", 1)
        values = {
            "year": 2026,
            "month": 11,
            "day": 25,
            "hour": 12,
            "minute": 0,
            "latitude": 40.0,
            "longitude": -90.0,
            "blockNumber": 1,
            "stationNumber": 23,
            "heightOfStationGroundAboveMeanSeaLevel": 100.0,
            "#1#airTemperature": 280.0,
            "#1#dewpointTemperature": 275.0,
            "#1#windSpeed": 10.0,
            "#1#windDirection": 270,
        }
        if template == 307096:
            values.update(
                {
                    "#2#airTemperature": 300.0,
                    "#1#nonCoordinatePressure": 100000.0,
                    "#1#pressure": 85000.0,
                }
            )
        else:
            values.update(
                {
                    "second": 0,
                    "#1#pressure": 100000.0,
                    "#2#pressure": 90000.0,
                    "#3#pressure": 80000.0,
                    "#4#pressure": 70000.0,
                    "#3#airTemperature": 260.0,
                    "#3#windSpeed": 20.0,
                    "#3#windDirection": 180,
                    "#1#extendedVerticalSoundingSignificance": 1 << 17,
                    "#1#timePeriod": 0,
                    "#2#timePeriod": 10,
                    "#3#timePeriod": 20,
                    "#1#latitudeDisplacement": 0.0,
                    "#3#latitudeDisplacement": 0.25,
                    "#1#nonCoordinateGeopotentialHeight": 100,
                    "#3#nonCoordinateGeopotentialHeight": 2000,
                }
            )
        for key, value in values.items():
            ec.codes_set(h, key, value)
        ec.codes_set(h, "pack", 1)
        path.write_bytes(ec.codes_get_message(h))
    finally:
        ec.codes_release(h)
    return path


def test_surface_real_bufr(ec, tmp_path):
    rows = NOAAGTSObsConv(errors="raise")._decode(make_bufr(ec, tmp_path / "surface"))
    assert len(rows) == 2
    mass, wind = rows
    assert mass["observation_t"] == 280
    assert mass["pres"] == mass["observation_pres"] == 100000
    assert mass["elev"] == 100
    assert mass["station"] == "01023"
    assert mass["lon"] == 270
    assert mass["quality_t"] is None
    assert mass["pressure_quality"] is None
    assert mass["cycle_time"] is None
    assert mass["type"] == 181 and wind["type"] == 281
    assert "observation_u" not in mass and "observation_t" not in wind
    assert wind["observation_u"] == pytest.approx(10)
    assert wind["observation_v"] == pytest.approx(0, abs=1e-12)
    assert 0.004 < mass["observation_q"] < 0.005


def test_process_decoder_matches_serial(ec, tmp_path):
    path = make_bufr(ec, tmp_path / "surface")
    script = f"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from earth2studio.data.noaa_gts import NOAAGTSObsConv, _decode_worker

if __name__ == "__main__":
    path = {str(path)!r}
    expected = NOAAGTSObsConv(errors="raise")._decode(path)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows, failures = pool.submit(_decode_worker, path).result(timeout=45)
    assert rows == expected
    assert not failures
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)  # noqa: S603


def test_sounding_replication_missing_and_drift(ec, tmp_path):
    rows = NOAAGTSObsConv(errors="raise")._decode(
        make_bufr(ec, tmp_path / "temp", 309052)
    )
    mass = [r for r in rows if r["type"] == 120]
    assert [r["pres"] for r in mass] == [100000, 80000]
    assert [r["observation_t"] for r in mass] == [280, 260]
    assert mass[0]["observation_pres"] == 100000
    assert "observation_pres" not in mass[1]
    assert mass[1]["lat"] == 40.25
    assert mass[1]["report_lat"] == 40
    assert mass[1]["time"] == TIME + timedelta(seconds=20)
    assert mass[1]["report_time"] == TIME
    assert mass[1]["elev"] == 2000
    assert not any(r["pres"] == 70000 for r in rows)


class Response:
    def __init__(self, features):
        self.features = features

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def json(self):
        return {"features": self.features, "numberMatched": len(self.features)}


def feature(i, time, family="IS", subtype="AA"):
    return {
        "id": i,
        "properties": {
            "time": time.strftime("%Y%m%d%H%M%SZ"),
            "a1a2": subtype,
            "t1t2": family,
            "s3_obj": f"wis2-data/incoming/{family}/{i}",
        },
    }


def test_receipt_pagination_overlap_and_satellite_exclusion():
    class Client:
        def get(self, url, params):
            family, offset = params["t1t2"], params["offset"]
            if family == "IS":
                data = [feature(i, TIME + timedelta(seconds=80 - i)) for i in range(80)]
            elif family == "IU":
                data = [
                    feature(1, TIME, "IU", "TA"),
                    feature(2, TIME, "IU", "KN"),
                    feature(3, TIME, "IU", "XX"),
                    feature(4, TIME, "IU", "AA"),
                ]
            else:
                data = []
            if "a1a2" in params:
                data = [f for f in data if f["properties"]["a1a2"] == params["a1a2"]]
            return Response(data[offset : offset + 50])

    rows = asyncio.run(
        NOAAGTSObsConv()._records(
            Client(), pd.Timestamp(TIME), pd.Timestamp(TIME + timedelta(minutes=2))
        )
    )
    assert len(rows) == 82
    assert len({r["s3_obj"] for r in rows}) == 82
    assert {r["a1a2"] for r in rows if r["t1t2"] == "IU"} == {"KN", "AA"}


@pytest.mark.parametrize("mode", ["repeat", "unsorted", "exhausted"])
def test_index_failure_is_not_silent(mode):
    class Client:
        def get(self, url, params):
            if mode == "unsorted":
                data = [feature(0, TIME), feature(1, TIME + timedelta(seconds=1))]
            else:
                data = [feature(i, TIME) for i in range(50)]
            return Response(data)

    with pytest.raises(RuntimeError):
        asyncio.run(
            NOAAGTSObsConv(max_pages=1 if mode == "exhausted" else 3)._records(
                Client(), pd.Timestamp(TIME), pd.Timestamp(TIME + timedelta(hours=1))
            )
        )


def test_index_seeks_history_and_bounds_concurrency():
    calls, active, peak = [], 0, 0
    data = [feature(i, TIME - timedelta(seconds=i)) for i in range(20000)]

    class DelayedResponse(Response):
        async def __aenter__(self):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            return self

        async def __aexit__(self, *args):
            nonlocal active
            active -= 1

    class Client:
        def get(self, url, params):
            calls.append(params)
            assert params["t1t2"] != "IU" or "a1a2" in params
            offset = params["offset"]
            return DelayedResponse(
                data[offset : offset + 50] if params["t1t2"] == "IS" else []
            )

    rows = asyncio.run(
        NOAAGTSObsConv()._records(
            Client(),
            pd.Timestamp(TIME - timedelta(seconds=10100)),
            pd.Timestamp(TIME - timedelta(seconds=10000)),
        )
    )
    assert {r["s3_obj"] for r in rows} == {
        f["properties"]["s3_obj"] for f in data[10000:10101]
    }
    assert sum(p["t1t2"] == "IS" for p in calls) < 35
    assert peak <= 8


@pytest.mark.asyncio
async def test_noaa_gts_index_timeout_retries(monkeypatch):
    calls = []
    sleep = AsyncMock()
    monkeypatch.setattr(module.asyncio, "sleep", sleep)

    class Client:
        def get(self, url, params):
            if params["t1t2"] == "IS":
                calls.append(params)
                raise TimeoutError("index timed out")
            return Response([])

    with pytest.raises(TimeoutError, match="index timed out"):
        await asyncio.wait_for(
            NOAAGTSObsConv(retries=2)._records(
                Client(), pd.Timestamp(TIME), pd.Timestamp(TIME)
            ),
            timeout=5,
        )
    assert len(calls) == 3
    assert len(sleep.await_args_list) == 2


@pytest.mark.parametrize("layout", ["long", "wide"])
def test_noaa_gts_call_mock(ec, tmp_path, monkeypatch, layout):
    path = make_bufr(ec, tmp_path / "data")
    source = NOAAGTSObsConv(
        layout=layout, cache=False, as_of=TIME + timedelta(minutes=1), verbose=False
    )
    calls = []

    async def records(client, lower, upper):
        assert client.timeout.total == 180
        assert client.timeout.connect == 10
        assert client.timeout.sock_read is None
        calls.append((lower, upper))
        return [{"s3_obj": "wis2-data/incoming/a"}, {"s3_obj": "wis2-data/incoming/b"}]

    async def download(*args, **kwargs):
        return str(path)

    monkeypatch.setattr(source, "_records", records)
    monkeypatch.setattr(module, "obstore_fetch_to_cache", download)
    store_factory = module.obstore_store_from_url

    def make_store(*args, **kwargs):
        store = store_factory(*args, **kwargs)
        assert store.client_options["timeout"] == "60s"
        assert store.client_options["connect_timeout"] == "10s"
        assert store.retry_config["max_retries"] == 3
        assert store.retry_config["retry_timeout"] == timedelta(seconds=180)
        return store

    monkeypatch.setattr(module, "obstore_store_from_url", make_store)
    aware = TIME.replace(tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=5)))
    result = source([aware, TIME], VARIABLES)
    assert len(result) == (5 if layout == "long" else 2)
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "test")
    )
    assert result.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in schema]
    assert result.attrs == {"source": source.SOURCE_ID}
    assert calls[0][1] == TIME + timedelta(minutes=1)
    selected = source(TIME, VARIABLES, ["lat"])
    assert len(selected) == len(result)
    assert list(selected) == ["lat"]
    assert source(TIME + timedelta(hours=1), VARIABLES).empty
    assert asyncio.run(source.fetch(TIME, VARIABLES)).equals(result)


def test_noaa_gts_exceptions():
    source = NOAAGTSObsConv(verbose=False)
    assert source([], "t").empty
    assert NOAAGTSObsConv(as_of=TIME - timedelta(days=2), verbose=False)(
        TIME, "t"
    ).empty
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
        {"max_pages": 1.5},
        {"max_pages": True},
        {"async_workers": 0},
        {"async_workers": True},
        {"decode_workers": 1.5},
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


def test_empty_index_does_not_start_decoder(monkeypatch):
    async def records(*args):
        return []

    def unexpected(*args, **kwargs):
        pytest.fail("Empty retrieval should not allocate a decoder pool or cache")

    source = NOAAGTSObsConv(decode_workers=2, verbose=False)
    monkeypatch.setattr(source, "_records", records)
    monkeypatch.setattr(module, "ProcessPoolExecutor", unexpected)
    source._cache = True
    monkeypatch.setattr(module, "datasource_cache_dir", unexpected)
    result = source(TIME, "t", ["time", "observation"])
    assert result.empty
    assert list(result) == ["time", "observation"]
    assert result.attrs == {"source": source.SOURCE_ID}


def test_thermodynamics_and_atmosphere():
    assert _values({"r": 0.01}, 100000)["q"] == pytest.approx(0.01 / 1.01)
    assert _values({"t": 280, "td": 290}, 100000)["q"] is None
    assert _values({"t": 280, "rh": 50}, None)["q"] is None
    assert _values({"speed": 0}, None)["u"] == 0
    assert _values({"speed": -1, "direction": 90}, 100000)["u"] is None
    assert _values({"t": 280, "rh": 50}, 100000)["q"] == pytest.approx(
        0.003087, abs=1e-5
    )
    assert _pressure(11000) == pytest.approx(22632, abs=1)
    assert _pressure(20000) == pytest.approx(5475, abs=2)
    assert _pressure(25000) == pytest.approx(2511, abs=2)
    assert _pressure(None) is None and _pressure(40000) is None


@pytest.mark.parametrize(
    "kind,template,extra,types",
    [
        ("aircraft", [311010], [(1008, "ABC"), (7010, 11000)], [None, None]),
        ("marine", [315009], [(1005, 12345), (10051, 102000)], [180, 280]),
        ("profiler", [321022], [(2003, 6), (7007, 1000)], [223]),
        ("profiler", [321022], [(2003, 3), (7007, 1000)], [None]),
    ],
)
def test_family_coordinates(monkeypatch, kind, template, extra, types):
    class EC:
        @staticmethod
        def codes_get_array(h, key):
            return template

    entries = [
        (4001, 2026),
        (4002, 11),
        (4003, 25),
        (4004, 15),
        (4005, 0),
        (5001, 40.0),
        (6001, -90.0),
        (7030, 50.0),
    ]
    entries += extra + [(12101, 280.0), (11001, 270), (11002, 10.0)]
    monkeypatch.setattr(module, "_entries", lambda ec, h: iter(entries))
    rows = _subset(EC, None)
    assert [r["type"] for r in rows] == types
    assert all(r["cycle_time"] is None for r in rows)
    if kind == "marine":
        assert rows[0]["pres"] is None
        assert "observation_pres" not in rows[0]
    elif kind == "aircraft":
        assert rows[0]["pres"] > 0
    else:
        assert rows[0]["pres"] is None


def test_noaa_gts_unsupported_bufr(ec, tmp_path):
    path = tmp_path / "tac"
    path.write_bytes(b"SYNOP NIL")
    with pytest.raises(ValueError, match="No BUFR"):
        NOAAGTSObsConv()._decode(path)
    h = ec.codes_bufr_new_from_samples("BUFR4")
    try:
        ec.codes_set_array(h, "unexpandedDescriptors", [301001])
        with pytest.raises(ValueError, match="Unsupported"):
            _subset(ec, h)
    finally:
        ec.codes_release(h)


def test_aircraft_primary_report_before_turbulence(ec, tmp_path):
    h = ec.codes_bufr_new_from_samples("BUFR4")
    path = tmp_path / "aircraft_turbulence"
    try:
        ec.codes_set(h, "masterTablesVersionNumber", 39)
        ec.codes_set_array(h, "inputDelayedDescriptorReplicationFactor", [0, 1])
        ec.codes_set_array(h, "unexpandedDescriptors", [311010])
        ec.codes_set(h, "unpack", 1)
        for key, value in {
            "#1#year": 2026,
            "#1#month": 11,
            "#1#day": 25,
            "#1#hour": 12,
            "#1#minute": 0,
            "#1#latitude": 40.0,
            "#1#longitude": -90.0,
            "#1#flightLevel": 11000,
            "#1#airTemperature": 230.0,
            "#1#windSpeed": 20.0,
            "#1#windDirection": 270,
            "#2#year": 2025,
            "#2#airTemperature": 290.0,
        }.items():
            ec.codes_set(h, key, value)
        ec.codes_set(h, "pack", 1)
        path.write_bytes(ec.codes_get_message(h))
    finally:
        ec.codes_release(h)
    rows = NOAAGTSObsConv(errors="raise")._decode(path)
    assert len(rows) == 2
    assert rows[0]["report_time"] == TIME
    assert rows[0]["observation_t"] == 230.0
    assert rows[1]["observation_u"] == pytest.approx(20.0)


def test_nil_subset_vs_undated_observation(monkeypatch):
    class EC:
        @staticmethod
        def codes_get_array(h, key):
            return [307080]

    assert _subset(EC, None, [(4001, None), (12101, None)]) == []
    with pytest.raises(ValueError, match="Missing decoded report time"):
        _subset(EC, None, [(4001, None), (12101, 280.0)])


@pytest.mark.parametrize("error", [OSError, TimeoutError])
def test_noaa_gts_download_errors(monkeypatch, error):
    source = NOAAGTSObsConv(cache=False, verbose=False)

    async def records(*args):
        return [{"s3_obj": "wis2-data/incoming/a"}]

    async def download(*args, **kwargs):
        raise error("download failed")

    monkeypatch.setattr(source, "_records", records)
    monkeypatch.setattr(module, "obstore_fetch_to_cache", download)
    with pytest.warns(RuntimeWarning, match="download failed"):
        assert source(TIME, "t").empty
    source.errors = "raise"
    with pytest.raises(error):
        source(TIME, "t")
    with pytest.raises(error, match="download failed"):
        asyncio.run(asyncio.wait_for(source.fetch(TIME, "t"), timeout=5))


@pytest.mark.parametrize("compressed", [False, True])
def test_multiple_subsets_and_aircraft_levels(ec, tmp_path, compressed):
    h = ec.codes_bufr_new_from_samples("BUFR4")
    path = tmp_path / "aircraft"
    try:
        ec.codes_set(h, "masterTablesVersionNumber", 39)
        ec.codes_set(h, "compressedData", int(compressed))
        ec.codes_set(h, "numberOfSubsets", 2)
        ec.codes_set_array(h, "inputDelayedDescriptorReplicationFactor", [2, 2])
        ec.codes_set_array(h, "unexpandedDescriptors", [311009])
        ec.codes_set(h, "unpack", 1)
        values = {
            "year": 2026,
            "month": 11,
            "day": 25,
            "hour": 12,
            "minute": 0,
            "second": 0,
            "latitude": 40.0,
            "longitude": -90.0,
            "flightLevel": 11000,
            "airTemperature": 230.0,
            "windSpeed": 20.0,
            "windDirection": 270,
        }
        iterator = ec.codes_bufr_keys_iterator_new(h)
        keys = []
        try:
            while ec.codes_bufr_keys_iterator_next(iterator):
                key = ec.codes_bufr_keys_iterator_get_name(iterator)
                if key.split("#")[-1] in values:
                    keys.append(key)
        finally:
            ec.codes_bufr_keys_iterator_delete(iterator)
        for key in keys:
            ec.codes_set_array(
                h, key, [values[key.split("#")[-1]]] * ec.codes_get_size(h, key)
            )
        ec.codes_set(h, "pack", 1)
        path.write_bytes(ec.codes_get_message(h))
    finally:
        ec.codes_release(h)
    rows = NOAAGTSObsConv(errors="raise")._decode(path)
    assert len(rows) == 8
    assert all(r["pres"] == pytest.approx(22632, abs=1) for r in rows)
    assert all("observation_pres" not in r for r in rows)


def test_unknown_message_warns_once(ec, tmp_path):
    h = ec.codes_bufr_new_from_samples("BUFR4")
    path = tmp_path / "unknown"
    try:
        ec.codes_set(h, "numberOfSubsets", 10)
        ec.codes_set_array(h, "unexpandedDescriptors", [301001])
        ec.codes_set(h, "pack", 1)
        path.write_bytes(ec.codes_get_message(h))
    finally:
        ec.codes_release(h)
    with pytest.warns(RuntimeWarning, match="Unsupported") as caught:
        assert NOAAGTSObsConv()._decode(path) == []
    assert len(caught) == 1


def test_noaa_gts_available(monkeypatch):
    calls = []

    async def records(self, client, lower, upper):
        calls.append((lower, upper))
        return [{"s3_obj": "candidate"}] if lower.year == 2026 else []

    monkeypatch.setattr(NOAAGTSObsConv, "_records", records)
    assert NOAAGTSObsConv.available(TIME)
    assert not NOAAGTSObsConv.available(datetime(1990, 1, 1))
    assert calls[0] == (TIME - timedelta(minutes=10), TIME + timedelta(minutes=10))


def test_disjoint_receipt_windows(monkeypatch):
    calls = []
    source = NOAAGTSObsConv(
        receipt_tolerance=timedelta(0), as_of=TIME + timedelta(days=3)
    )

    async def records(client, lower, upper):
        calls.append((lower, upper))
        return []

    monkeypatch.setattr(source, "_records", records)
    source([TIME, TIME + timedelta(days=1), TIME + timedelta(minutes=5)], "t")
    assert calls == [
        (TIME - timedelta(minutes=10), TIME + timedelta(minutes=15)),
        (TIME + timedelta(days=1, minutes=-10), TIME + timedelta(days=1, minutes=10)),
    ]


@pytest.mark.parametrize("failure", [False, True])
def test_temporary_cache_overlapping_calls(monkeypatch, tmp_path, failure):
    source = NOAAGTSObsConv(cache=False, verbose=False)
    monkeypatch.setattr(
        module, "datasource_cache_dir", lambda *args: str(tmp_path / "cache")
    )

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def fetch(time, *args):
            Path(source.cache).mkdir(exist_ok=True)
            if time == 1:
                entered.set()
                await release.wait()
            elif failure:
                raise RuntimeError("expected")
            return time

        monkeypatch.setattr(source, "_fetch", fetch)
        first = asyncio.create_task(source.fetch(1, "t"))
        await entered.wait()
        if failure:
            with pytest.raises(RuntimeError, match="expected"):
                await source.fetch(2, "t")
        else:
            assert await source.fetch(2, "t") == 2
        assert Path(source.cache).is_dir()
        release.set()
        assert await first == 1
        assert not Path(source.cache).exists()

    asyncio.run(run())


def test_cancel_drains_downloads(monkeypatch, tmp_path):
    source = NOAAGTSObsConv(cache=False, async_timeout=0.1, verbose=False)
    monkeypatch.setattr(
        module, "datasource_cache_dir", lambda *args: str(tmp_path / "cache")
    )
    drained = []

    async def records(*args):
        return [{"s3_obj": f"wis2-data/incoming/{i}"} for i in range(3)]

    async def download(*args, **kwargs):
        try:
            await asyncio.sleep(60)
        finally:
            assert Path(source.cache).exists()
            drained.append(True)

    monkeypatch.setattr(source, "_records", records)
    monkeypatch.setattr(module, "obstore_fetch_to_cache", download)
    with pytest.raises(TimeoutError):
        asyncio.run(source.fetch(TIME, "t"))
    assert len(drained) == 3
    assert not Path(source.cache).exists()


@pytest.mark.slow
def test_noaa_gts_fetch():
    now = datetime.now(timezone.utc)
    source = NOAAGTSObsConv(
        time_tolerance=timedelta(minutes=15),
        receipt_tolerance=(timedelta(hours=-1), timedelta(hours=2)),
        as_of=now,
        async_timeout=1800,
    )
    result = source(now - timedelta(hours=1), VARIABLES)
    assert not result.empty
    assert set(result.variable) == set(VARIABLES)
    assert result.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in source.SCHEMA]


@pytest.mark.slow
def test_noaa_gts_cache(tmp_path):
    import aiohttp

    source = NOAAGTSObsConv(verbose=False)

    async def run():
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        async with aiohttp.ClientSession() as client:
            records = await source._records(client, now - pd.Timedelta(minutes=5), now)
        assert records
        store = module.obstore_store_from_url(source.BASE_URL)
        path = await module.obstore_fetch_to_cache(
            store, records[0]["s3_obj"], str(tmp_path), atomic=True
        )
        stat = Path(path).stat()
        again = await module.obstore_fetch_to_cache(
            store, records[0]["s3_obj"], str(tmp_path), atomic=True
        )
        assert path == again and Path(again).stat().st_mtime_ns == stat.st_mtime_ns
        assert stat.st_size > 0

    asyncio.run(run())
