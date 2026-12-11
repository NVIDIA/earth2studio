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
import base64
import gzip
import hashlib
import json
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import (
    WIS2Marine,
    WIS2ObsConv,
    WIS2Synop,
    WIS2Temp,
    fetch_dataframe,
)
from earth2studio.data import wis2 as mod
from earth2studio.data.utils_ncep import _NCEP_PREPBUFR_WIDE_SCHEMA
from earth2studio.data.wis2 import (
    _classification,
    _entries,
    _subset,
    _values,
    decode_wis2,
)

pytestmark = pytest.mark.timeout(30)

TIME = datetime(2026, 11, 30, 12)
VARIABLES = ["u", "v", "q", "t", "pres"]

_HEADER = [
    (1001, 12),
    (1002, 345),
    (4001, 2026),
    (4002, 11),
    (4003, 30),
    (4004, 15),
    (4005, 0),
    (5001, 45),
    (6001, -10),
    (7030, 100),
]


def test_real_wis2_synop_bufr(tmp_path):
    # Morocco WIS2, 2026-12-09 18 UTC, templates 301150 + 307080.
    # Retained verbatim (base64 for a small, reviewable binary fixture) from
    # Canada's Global Replay; exercises real Earth2BUFR/Arrow/message selection.
    payload = base64.b64decode(
        "QlVGUgAA+gQAABYAABAAAAAAAAIAHAAH6gwJEgAAAAALAAABgMGWx1AAAM0ABOIAAANj"
        "AxNDEAAAAAAAAAAAAAAHhGoyKpgAAAAAAAAAAAAAAAAAAAAAAv1YTIBejTShYjpiX4Ev"
        "7K3UDz9H///////wAzdctSL/39RtZ//4AD//40AFtPKGAIIgLaAB/+R/yf/////////"
        "///////////4/0pT9H/3/////+/oAAv+gAPADP6QAOLq/pAB///GsYJ/ZBANff2/4"
        "EjTH/BI//9+j//f///////////////////v0f//////////////////////wNzc3Nw=="
    )
    path = tmp_path / "synop.bufr"
    path.write_bytes(payload)
    rows = decode_wis2(str(path))
    assert WIS2Synop._decode(str(path)) == rows
    assert WIS2Marine._decode(str(path)) == []
    assert WIS2Temp._decode(str(path)) == []
    mass = next(row for row in rows if "observation_t" in row)
    wind = next(row for row in rows if row["type"] == 281)
    assert (mass["type"], wind["type"]) == (181, 281)
    assert mass["report_time"] == pd.Timestamp("2026-12-09 18:00")
    assert 95000 < mass["pres"] < 103000
    assert 270 < mass["observation_t"] < 310
    assert 0 < mass["observation_q"] < 0.02
    assert abs(wind["observation_u"]) < 20
    assert abs(wind["observation_v"]) < 20


def test_surface_pressure_height_and_primary_observations():
    entries = _HEADER + [
        (7031, 105),
        (10004, 99000),
        (10051, 101325),  # MSLP is never station pressure.
        (7004, 85000),  # Standard pressure/geopotential pair is not a level.
        (10009, 1500),
        (7032, 2),
        (12101, 290),
        (12103, 280),
        (7032, 18),
        (11001, 270),
        (11002, 5),
        (7032, None),
        (11001, 90),  # Later averaging period must not replace primary wind.
        (11002, 20),
    ]
    mass, pressure, wind = _subset({307080}, entries)
    assert (mass["type"], wind["type"]) == (181, 281)
    assert (mass["elev"], pressure["elev"], wind["elev"]) == (102, 105, 118)
    assert pressure["observation_pres"] == wind["pres"] == 99000
    assert wind["observation_u"] == pytest.approx(5)
    assert "observation_u" not in mass and "observation_t" not in wind
    assert mass["cycle_time"] == pd.Timestamp("2026-11-30 12:00")
    assert mass["station"] == "12345"
    assert mass["pressure_quality"] is None
    assert pressure["pressure_quality"] == mass["quality_q"] == wind["quality_u"] == 2
    missing_pressure = _subset({307080}, [(c, v) for c, v in entries if c != 10004])
    assert all(
        r["pres"] is None and r["pressure_quality"] is None for r in missing_pressure
    )
    assert "observation_q" not in missing_pressure[0]
    assert "observation_pres" not in missing_pressure[0]


def test_nested_temp_retains_level_drift_and_time():
    scalar = pa.scalar(
        {
            "levels": [
                {
                    "B004086": 60,
                    "B008042": 65536,
                    "B007004": 85000,
                    "B010009": 1500,
                    "B005015": 0.1,
                    "B006015": 0.2,
                    "B012101": 280,
                    "B011001": 180,
                    "B011002": 10,
                },
                {
                    "B004086": 600,
                    "B008042": 0,
                    "B007004": 50000,
                    "B010009": 5500,
                    "B005015": 0.5,
                    "B006015": 1.2,
                    "B012101": 250,
                    "B011001": 270,
                    "B011002": 20,
                },
            ]
        }
    )
    rows = _subset({309052}, _HEADER + list(_entries("profile", scalar)))
    assert [r["type"] for r in rows] == [120, 220, 120, 220]
    assert [r["pres"] for r in rows] == [85000, 85000, 50000, 50000]
    assert rows[0]["level_cat"] == 1
    assert rows[2]["elev"] == 5500
    assert rows[2]["lat"] == 45.5 and rows[2]["lon"] == 351.2
    assert rows[2]["report_lat"] == 45 and rows[2]["report_lon"] == 350
    assert rows[2]["time"] - rows[2]["report_time"] == pd.Timedelta(minutes=10)
    assert "observation_pres" not in rows[0]


def test_humidity_tetens_precedence_and_invalid_values():
    # At 273.16 K the specified NCEP saturation pressure is exactly 610.78 Pa.
    expected = 0.622 * 610.78 / (100000 - 0.378 * 610.78)
    assert _values({"td": 273.16}, 100000)["q"] == pytest.approx(expected)
    assert _values({"t": 273.16, "rh": 100}, 100000)["q"] == pytest.approx(expected)
    assert _values({"q": 0.01, "r": 0.02, "td": 273.16}, 100000)["q"] == 0.01
    assert _values({"r": 0.02, "td": 273.16}, None)["q"] == pytest.approx(0.02 / 1.02)
    assert _values({"td": 300, "t": 270, "rh": 50}, 100000)["q"] is None
    assert _values({"td": 300}, 100)["q"] is None
    values = _values(
        {"t": float("inf"), "q": -1, "u": float("nan"), "speed": float("inf")}, None
    )
    assert all(v is None for v in values.values())


def test_qualified_aircraft_and_profiler_only(tmp_path):
    for descriptors in (
        {307092},
        {315009},
        {311010},
        {311008},
        {7007, 11001, 11002, 2003},
        {307080, 309052},
    ):
        with pytest.raises(ValueError, match="Unsupported or ambiguous"):
            _classification(descriptors)
    aircraft = _subset(
        {311001}, _HEADER + [(7002, 9000), (12001, 240), (11001, 270), (11002, 40)]
    )
    assert [r["type"] for r in aircraft] == [131, 231]
    assert all(r["pres"] is None and r["pressure_quality"] is None for r in aircraft)
    entries = _HEADER + [(2003, 6), (7007, 150), (11001, 90), (11002, 5)]
    profiler = _subset({321022}, entries)
    assert len(profiler) == 1 and profiler[0]["type"] == 223
    assert profiler[0]["elev"] == 150 and profiler[0]["pressure_quality"] is None
    with pytest.raises(ValueError, match="equipment code 6"):
        _subset({321022}, [(c, 1 if c == 2003 else v) for c, v in entries])
    # pybufrkit tests/data/profiler_european.bufr; first wind independently
    # decoded with ecCodes: 0.9 m/s at 51 degrees, height 195 m.
    path = tmp_path / "profiler.bufr"
    path.write_bytes(
        base64.b64decode(
            "QlVGUgABqgMAABIAAGIAgAJgDQEODB8VOwAAADQABGB97H69gEOBQABlwsgAMDgwNTkg"
            "ICAgICAgICAgICABqgbDhilAAAIAAABGAAAAAAAaAAABgMEg1RUZFBkVCBUEGUEAHwHV"
            "FgAAAT4AEB3PvY/XtoNIpABzmQ8oUD4QBQNkAEq1QzAJVQCxMCc6ozgDKoCwyBSR"
            "UTgBFUCobArAqs4A6qBONgWcVVkBdVAoGQLsKqgA0qgVi4GFVVTAaVQKxQDKKqp"
            "AIqoEwoBo1VSQC1UBoZA2SqCABiqA4JgcGVCEBxVA5DgOhKqkA0qgmA4Hflf///V/"
            "/wYD3Sv///q//4KB/dX///1f/8FBBmr///6v/+CAhvV///9X//BQRVq///+r//ggI6"
            "Ff///V//wUEkiv///q//4OCWBX///1f/8EBM4r///6v/+CAnZV///9X//BAUKq///+"
            "r//ggKUVf///V//wQFRqv///q//4ICspX///1f/8EBYMr///6v/+CAtCV///9X//BQW"
            "/K///+r//ggLu1f///V//wQF+6v///q//4IA3Nzc3"
        )
    )
    rows = WIS2ObsConv._decode(str(path))
    assert len(rows) == 12
    assert all(row["type"] == 223 and row["class"] == "PROFLR" for row in rows)
    assert rows[0]["elev"] == 195
    assert rows[0]["observation_u"] == pytest.approx(-0.9 * np.sin(np.deg2rad(51)))
    assert rows[0]["observation_v"] == pytest.approx(-0.9 * np.cos(np.deg2rad(51)))


def _header(time=TIME, station=1):
    return [
        (1001, 10),
        (1002, station),
        (4001, time.year),
        (4002, time.month),
        (4003, time.day),
        (4004, time.hour),
        (4005, time.minute),
        (5001, 54),
        (6001, -8),
        (7030, 500),
    ]


def _surface(temperature=288):
    return json.dumps(
        [
            [
                307080,
                _header()
                + [(10004, 95000), (12101, temperature), (12103, 283)]
                + [(7032, 10), (11001, 0), (11002, 5)],
            ]
        ]
    ).encode()


def _notice(id="surface", minute=0, data_id=None, url=None):
    return {
        "id": id,
        "properties": {
            "pubtime": (TIME + timedelta(minutes=minute)).isoformat() + "Z",
            "data_id": data_id or id,
            "metadata_id": "test-publisher",
            "topic": "origin/a/wis2/test/data/core/weather/surface-based-observations",
        },
        "links": [
            {
                "rel": "canonical",
                "href": url or f"https://payload.test/{id}?token=test",
            }
        ],
    }


def _page(notices, total=None, next_url=None):
    return {
        "features": notices,
        "numberMatched": len(notices) if total is None else total,
        "numberReturned": len(notices),
        "links": [{"rel": "next", "href": next_url}] if next_url else [],
    }


@pytest.fixture
def replay(monkeypatch, tmp_path):
    """HTTP-only fake plus normalized decoder input; no binary fixture required.

    The JSON payload stands in for Earth2BUFR's ordered descriptor entries.
    The real _subset produces all metadata, SI values and quality flags.
    """
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    notice = _notice()
    routes = {
        WIS2ObsConv.BASE_URL: _page([notice]),
        notice["links"][0]["href"]: gzip.compress(_surface()),
    }
    requests, decoded = [], []

    @asynccontextmanager
    async def get(client, url, **kwargs):
        requests.append((url, kwargs))
        body = routes[url]
        if callable(body):
            body = await body()
        if isinstance(body, Exception):
            raise body

        if isinstance(body, dict):
            body = json.dumps(body).encode()

        async def chunks(size):
            for start in range(0, len(body), size):
                yield body[start : start + size]

        yield SimpleNamespace(
            raise_for_status=lambda: None,
            headers={},
            content=SimpleNamespace(iter_chunked=chunks),
        )

    def decode(path, templates=None):
        payload = Path(path).read_bytes()
        decoded.append(payload)
        return [
            row
            for template, entries in json.loads(payload)
            if templates is None or template in templates
            for row in _subset({template}, entries)
        ]

    monkeypatch.setattr(mod.aiohttp.ClientSession, "get", get)
    monkeypatch.setattr(mod, "decode_wis2", decode)
    return SimpleNamespace(routes=routes, requests=requests, decoded=decoded)


def test_wis2_call_layouts_projection_and_cache(replay):
    source = WIS2ObsConv(verbose=False)
    wide = source(TIME, VARIABLES)
    assert pa.Schema.from_pandas(wide).remove_metadata() == (
        _NCEP_PREPBUFR_WIDE_SCHEMA.remove_metadata()
    )
    assert len(wide) == 2
    assert wide.attrs["source"] == source.SOURCE_ID
    assert wide["station"].tolist() == ["10001", "10001"]
    assert wide["lon"].tolist() == [352, 352]
    assert wide["pres"].tolist() == [95000, 95000]
    values = [wide[f"observation_{v}"].dropna().item() for v in VARIABLES]
    assert values == pytest.approx([0, -5, 0.00799218078, 288, 95000], rel=1e-6)

    long = WIS2ObsConv(layout="long", verbose=False)(TIME, VARIABLES)
    assert (
        pa.Schema.from_pandas(long).remove_metadata() == source.SCHEMA.remove_metadata()
    )
    assert long["variable"].tolist() == VARIABLES
    assert long["observation"].tolist() == pytest.approx(values)
    assert long["quality"].tolist() == [2] * 5
    fields = ["station", "observation_t", "report_time"]
    pd.testing.assert_frame_equal(
        source(TIME, "t", fields=fields), wide.loc[[0], fields]
    )
    projection = pa.schema(
        [source.SCHEMA.field(name) for name in ("variable", "observation")]
    )
    projected = WIS2ObsConv(layout="long", verbose=False)(TIME, "t", fields=projection)
    assert (
        pa.Schema.from_pandas(projected).remove_metadata()
        == projection.remove_metadata()
    )
    assert projected["observation"].tolist() == [288]
    # All four calls share the cached, decompressed payload.
    assert (
        sum(url.startswith("https://payload.test/") for url, _ in replay.requests) == 1
    )
    assert len(list(Path(source.cache).glob("*.bufr"))) == 1
    with pytest.raises(KeyError):
        source(TIME, "t", fields=["not_a_field"])


def test_wis2_family_sources_select_before_download(replay):
    families = [
        (WIS2Synop, "synop", "IS", 307080, 181, "ADPSFC"),
        (WIS2Marine, "buoy", "IO", 315008, 180, "SFCSHP"),
        (WIS2Temp, "upper-air", "IU", 309052, 120, "ADPUPA"),
    ]
    notices = []
    for source_type, topic, heading, template, _, _ in families:
        notice = _notice(topic)
        notice["properties"]["topic"] += "/" + topic
        notices.append(notice)
        # Each payload also contains an unrelated report: template filtering
        # must still apply after notification selection.
        pressure_code = 7004 if source_type is WIS2Temp else 10004
        entries = _header() + [(pressure_code, 95000), (12101, 280)]
        replay.routes[notice["links"][0]["href"]] = json.dumps(
            [[template, entries], [311001, entries]]
        ).encode()
        gts = _notice("gts")
        gts["properties"]["gts"] = {"ttaaii": heading + "XX01"}
        assert source_type._accept_notice(gts)
    replay.routes[WIS2ObsConv.BASE_URL] = _page(notices)
    for source_type, topic, _, _, report_type, family in families:
        replay.requests.clear()
        frame = source_type(cache=False, verbose=False)(TIME, "t")
        assert frame["type"].tolist() == [report_type]
        assert frame["class"].tolist() == [family]
        assert frame.attrs["source"] == source_type.SOURCE_ID
        assert [url for url, _ in replay.requests[1:]] == [
            _notice(topic)["links"][0]["href"]
        ]


def test_wis2_closed_report_window_keeps_profile_levels(replay):
    reports = []
    for station, minute, drift in [
        (1, -30, -600),
        (2, 0, 600),
        (3, -31, 600),
        (4, 1, -600),
    ]:
        # Identical-valued levels are distinct observations. Level times can lie
        # outside the window; only the report header decides inclusion.
        level = [(4086, drift), (7004, 85000), (10009, 1500), (12101, 280)]
        reports.append(
            [309052, _header(TIME + timedelta(minutes=minute), station) + level * 2]
        )
    replay.routes[_notice()["links"][0]["href"]] = json.dumps(reports).encode()
    source = WIS2ObsConv(
        cache=False,
        verbose=False,
        search_tolerance=(timedelta(minutes=-10), timedelta(minutes=5)),
    )
    cache = Path(source.cache)
    frame = source([TIME, TIME], "t")
    assert replay.requests[0][1]["params"]["datetime"] == (
        "2026-11-30T11:50:00Z/2026-11-30T12:05:00Z"
    )
    assert frame["station"].tolist() == ["10001", "10001", "10002", "10002"]
    assert frame["observation_t"].tolist() == [280] * 4
    assert frame["report_time"].tolist() == [
        pd.Timestamp(TIME) + pd.Timedelta(minutes=m) for m in (-30, -30, 0, 0)
    ]
    assert frame["time"].tolist() == [
        pd.Timestamp(TIME) + pd.Timedelta(minutes=m) for m in (-40, -40, 10, 10)
    ]
    assert not cache.exists()

    late = _notice("late", 60)
    replay.routes[late["links"][0]["href"]] = _surface()
    source = WIS2ObsConv(
        cache=False,
        verbose=False,
        time_tolerance=timedelta(0),
        search_tolerance=timedelta(0),
    )
    later = TIME + timedelta(hours=1)
    replay.routes[source.BASE_URL] = _page([])
    assert source(TIME, "t").empty
    replay.routes[source.BASE_URL] = _page([late])
    assert source(later, "t").empty
    pages = iter([_page([]), _page([late])])

    async def next_page():
        return next(pages)

    replay.routes[source.BASE_URL] = next_page
    assert source([TIME, later], "t").empty

    old = _notice("old", data_id="report")
    corrected = _notice("corrected", 60, "report")
    replay.routes[old["links"][0]["href"]] = _surface(280)
    replay.routes[corrected["links"][0]["href"]] = _surface(290)
    source.time_tolerance = (pd.Timedelta(hours=-1), pd.Timedelta(0))
    pages = iter([_page([old]), _page([corrected])])
    frame = source([TIME, later], "t")
    assert sorted(frame["observation_t"].tolist()) == [280, 290]

    replay.routes[corrected["links"][0]["href"]] = _surface(280)
    pages = iter([_page([old]), _page([corrected])])
    replay.decoded.clear()
    assert source([TIME, later], "t")["observation_t"].tolist() == [280]
    assert len(replay.decoded) == 1


def test_wis2_pagination_corrections_and_retransmissions(replay):
    url = _notice()["links"][0]["href"]
    old = _notice("old", data_id="report", url=url)
    replay.routes[WIS2ObsConv.BASE_URL] = _page([old])
    replay.routes[url] = _surface(280)
    source = WIS2ObsConv(verbose=False)
    assert source(TIME, "t")["observation_t"].tolist() == [280]

    old["properties"]["pubtime"] = (TIME - timedelta(minutes=10)).isoformat() + "Z"
    correction = _notice("correction-a", -5, "report")
    winner = _notice("correction-z", -5, "report", url)
    duplicate = _notice("retransmission", -4)
    failed_old = _notice("failed-old", -3, "failed-report")
    failed_new = _notice("failed-new", -2, "failed-report")
    after_cutoff = _notice("after-cutoff")
    after_cutoff["properties"]["pubtime"] = "2026-11-30T12:00:00.000001Z"
    notices = [old, correction, winner, duplicate, failed_old, failed_new, after_cutoff]
    replay.routes[WIS2ObsConv.BASE_URL] = _page(notices[:2], 7, "?offset=2")
    next_url = WIS2ObsConv.BASE_URL + "?offset=2"
    replay.routes[next_url] = _page(notices[2:], 7)
    replay.routes[url] = _surface(290)
    replay.routes[duplicate["links"][0]["href"]] = _surface(290)
    replay.routes[failed_new["links"][0]["href"]] = OSError("correction unavailable")
    replay.decoded.clear()
    replay.requests.clear()
    with pytest.warns(RuntimeWarning, match="failed-new.*correction unavailable"):
        frame = source(TIME, "t")
    assert frame["observation_t"].tolist() == [290]
    assert replay.decoded == [_surface(290)]
    assert replay.requests[:2] == [
        (
            WIS2ObsConv.BASE_URL,
            {
                "params": {
                    "f": "json",
                    "limit": 500,
                    "topic": source.topic,
                    "sortby": "pubtime",
                    "datetime": "2026-11-30T11:30:00Z/2026-11-30T12:00:00Z",
                },
            },
        ),
        (next_url, {"params": None}),
    ]
    payload_urls = [requested for requested, _ in replay.requests[2:]]
    assert sorted(payload_urls) == sorted(
        [url, duplicate["links"][0]["href"], failed_new["links"][0]["href"]]
    )


def test_wis2_incomplete_or_repeated_pagination_raises(replay):
    source = WIS2ObsConv(cache=False, verbose=False)
    cache = Path(source.cache)
    replay.routes[WIS2ObsConv.BASE_URL] = _page([_notice()], total=2)
    with pytest.raises(RuntimeError, match="ended before numberMatched"):
        source(TIME, "t")
    replay.routes[WIS2ObsConv.BASE_URL] = _page([_notice()], 2, "?offset=1")
    replay.routes[WIS2ObsConv.BASE_URL + "?offset=1"] = _page([_notice()], 2)
    with pytest.raises(RuntimeError, match="repeated a page"):
        source(TIME, "t")
    assert not replay.decoded
    assert not cache.exists()


@pytest.mark.asyncio
async def test_wis2_failure_drains_downloads_before_cache_cleanup(replay):
    started, failed, release, finished = (asyncio.Event() for _ in range(4))
    source = WIS2ObsConv(cache=False, errors="raise", verbose=False)
    cache = Path(source.cache)
    slow, broken = _notice("slow"), _notice("broken")
    replay.routes[WIS2ObsConv.BASE_URL] = _page([slow, broken])

    async def slow_payload():
        started.set()
        await release.wait()
        assert cache.is_dir()
        finished.set()
        return _surface()

    async def broken_payload():
        await started.wait()
        failed.set()
        raise OSError("download failed")

    replay.routes[slow["links"][0]["href"]] = slow_payload
    replay.routes[broken["links"][0]["href"]] = broken_payload
    task = asyncio.create_task(source.fetch(TIME, VARIABLES))
    try:
        await asyncio.wait_for(failed.wait(), 5)
        assert not task.done()
        assert cache.is_dir()
    finally:
        release.set()
        with pytest.raises(OSError, match="download failed"):
            await asyncio.wait_for(task, 5)
    assert finished.is_set()
    assert replay.decoded == [_surface()]
    assert not cache.exists()


def test_wis2_healda_adapter_and_loader_retains_five_observations(replay):
    adapter = pytest.importorskip("healda.observations.adapters.e2s_nnja")
    conv = pytest.importorskip("healda.observations.loaders.nnja_conventional")
    frame = fetch_dataframe(
        WIS2ObsConv(cache=False, verbose=False),
        np.array([TIME], dtype="datetime64[ns]"),
        np.array(VARIABLES),
    )
    assert frame.attrs["request_time"][0] == np.datetime64(TIME)
    tables = adapter.analysis_tables(prepbufr=frame, ir_channels=None)[
        "prepbufr_tables"
    ]
    assert tables
    for table in tables.values():
        assert table["POB"].to_pylist() == [950, 950]
    loader = conv.NNJAConvLoader(
        normalize=False,
        include_gpsro=False,
        obs_context_hours=(-45, 3),
        prepbufr_table_source=tables,
    )
    result = asyncio.run(loader.sel_time(pd.DatetimeIndex(frame.attrs["request_time"])))
    observations = result["obs_v2"][0].to_pandas()
    assert len(observations) == 5


@pytest.mark.asyncio
async def test_wis2_public_destinations(monkeypatch):
    from yarl import URL

    async with mod._http_session(2) as client:
        assert client.headers["Accept-Encoding"] == "identity"
        for host in (
            "127.0.0.1",
            "169.254.169.254",
            "[::1]",
            "[::ffff:127.0.0.1]",
            "127.1",
            "2130706433",
            "0x7f000001",
            "0177.0.0.1",
            "127.0.0.1.",
        ):
            with pytest.raises(ValueError, match="Non-public"):
                await client.get(f"http://{host}/data")
            params = SimpleNamespace(
                url=URL("https://public.example/data"),
                response=SimpleNamespace(headers={"Location": f"http://{host}/data"}),
            )
            with pytest.raises(ValueError, match="Non-public"):
                await mod._check_destination(client, None, params)

    async def resolve(*args, **kwargs):
        return [{"host": "10.0.0.1"}]

    monkeypatch.setattr(mod.aiohttp.resolver.ThreadedResolver, "resolve", resolve)
    resolver = mod._PublicResolver()
    try:
        with pytest.raises(ValueError, match="Non-public"):
            await resolver.resolve("publisher.example")
    finally:
        await resolver.close()


def test_wis2_payload_byte_limits(replay, monkeypatch):
    monkeypatch.setattr(mod, "_MAX_PAYLOAD_BYTES", 128)
    source = WIS2ObsConv(errors="raise", verbose=False)
    url = _notice()["links"][0]["href"]
    for data in (b"x" * 129, gzip.compress(b"x" * 129)):
        replay.routes[url] = data
        with pytest.raises(ValueError, match="byte limit"):
            source(TIME, "t")
        notice = _notice()
        notice["properties"]["content"] = {
            "encoding": "base64",
            "value": base64.b64encode(data).decode(),
        }
        replay.routes[WIS2ObsConv.BASE_URL] = _page([notice])
        with pytest.raises(ValueError, match="byte limit"):
            source(TIME, "t")
        replay.routes[WIS2ObsConv.BASE_URL] = _page([_notice()])
    assert not replay.decoded

    monkeypatch.setattr(mod, "_MAX_INDEX_BYTES", 128)
    with pytest.raises(ValueError, match="byte limit"):
        source(TIME, "t")


def test_wis2_integrity_rejects_stale_correction(replay):
    notice = _notice("correction")
    expected = _surface(290)
    notice["properties"]["integrity"] = {
        "method": "sha256",
        "value": base64.b64encode(hashlib.sha256(expected).digest()).decode(),
    }
    replay.routes[WIS2ObsConv.BASE_URL] = _page([notice])
    url = notice["links"][0]["href"]
    replay.routes[url] = _surface(280)
    source = WIS2ObsConv(errors="raise", verbose=False)
    with pytest.raises(ValueError, match="integrity mismatch"):
        source(TIME, "t")
    assert not list(Path(source.cache).glob("*.bufr"))
    assert not replay.decoded
    replay.routes[url] = expected
    assert source(TIME, "t")["observation_t"].tolist() == [290]


def test_wis2_real_table_version_and_buoy_heights(tmp_path):
    # First pybufrkit tests/benchmark_data/bssh_178.bufr message, WMO v13.
    # Independently decoded with ecCodes: 0.5 m/s at 263 degrees.
    old = base64.b64decode(
        "QlVGUgABUAMAABYAAGIAgACyDQEMCh8KAAAAAAAAAAA0AAGyfcp9QAAumleAOiYTADMwMjky"
        "MjEgIAAAAAAAAAAAAVB9vCZ9uvIAAAAARgAAAAAACgAAAYDHWwAAAPAAS4AAJAWtSyGgpqgn"
        "kCcnqyeQIiepkCggqSKh77lPqAOiYTF00rwl5BL5j////////////////////5SWer/////"
        "//4BLf/uea5VdP////////////////////////////////////////////////////////////////////"
        "///////////////////////////////////A+j/8T+0HAF+/t///3xP+BG/t//+AS3/74jnmucP//"
        "74n////wCWH3xAAH///////////fE////gAn//////////////////////////////gAA3Nzc3"
    )
    path = tmp_path / "old.bufr"
    path.write_bytes(old)
    with pytest.warns(RuntimeWarning, match="Unqualified BUFR master table version 13"):
        assert decode_wis2(str(path)) == []

    # ecCodes-encoded WMO v44 template 315008: pressure 101100 Pa, T 289 K,
    # Td 280 K, wind 3.4 m/s at 270 degrees; sensors 2.5/4.5 m above water.
    path.write_bytes(
        base64.b64decode(
            "QlVGUgAAlwQAABYAAGIAAAAAAf9uLAAH3AofAAIAAAAJAAABgM8IAABsAP//////////////"
            "////////////////+/VhUgGrPwCBsyBO/f/4DLhyNrB/At///DgIv/////////////////"
            "///////////////////////////////////////////gH/gH/8A/AANzc3Nw=="
        )
    )
    rows = WIS2Marine._decode(str(path))
    temperature = next(row for row in rows if "observation_t" in row)
    pressure = next(row for row in rows if "observation_pres" in row)
    wind = next(row for row in rows if "observation_u" in row)
    assert temperature["observation_t"] == 289
    assert temperature["elev"] == 2.5
    assert temperature["pressure_quality"] is None
    assert pressure["observation_pres"] == 101100
    assert pressure["elev"] is None and pressure["pressure_quality"] == 2
    assert wind["observation_u"] == pytest.approx(3.4)
    assert wind["elev"] == 4.5

    # ecCodes-encoded v44 SYNOP/ship: ground 18.4 m, barometer 23.5 m;
    # the SYNOP temperature/humidity sensor is 3.5 m above ground.
    for source, payload in (
        (
            WIS2Synop,
            "QlVGUgAA4AQAABYAAGIAAAAAAf9uLAAH3AofAAIAAAAJAAABgMdQAAC1AP////////////"
            "/////////////////v1YVIBqz8AgbMgBBYCEXO/f//////////+ArzhyNrB////////////"
            "/////////gAB////////////////////////////////////////////////////////"
            "////////////////////////////////////////////////////////////////////"
            "///////////////+Dc3Nzc=",
        ),
        (
            WIS2Marine,
            "QlVGUgAAsAQAABYAAGIAAAAAAf9uLAAH3AofAAIAAAAJAAABgMgJAACFAP////////////"
            "//+/VhUgG1ghNAQWAhFzv3////////+4cn//9tYP////////////////////////8A////"
            "////////////////////////////////////////////////////////////////////"
            "/////////////////////Dc3Nzc=",
        ),
    ):
        path.write_bytes(base64.b64decode(payload))
        rows = source._decode(str(path))
        pressure = next(row for row in rows if "observation_pres" in row)
        assert pressure["elev"] == 23.5
        assert pressure["pressure_quality"] == 2
        assert sum(row["pressure_quality"] is not None for row in rows) == 1
        if source is WIS2Synop:
            temperature = next(row for row in rows if "observation_t" in row)
            assert temperature["elev"] == pytest.approx(21.9)
            assert "observation_q" in temperature


@pytest.mark.asyncio
async def test_wis2_cancel_drains_decoder(replay, monkeypatch):
    started, release = threading.Event(), threading.Event()
    source = WIS2ObsConv(cache=False, verbose=False)
    cache = Path(source.cache)

    def decode(path):
        started.set()
        assert release.wait(5)
        assert Path(path).is_file()
        return []

    monkeypatch.setattr(mod, "decode_wis2", decode)
    task = asyncio.create_task(source.fetch(TIME, "t"))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done() and cache.exists()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not cache.exists()
