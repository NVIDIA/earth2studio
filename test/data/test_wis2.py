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
from earth2studio.data.wis2 import _subset

pytestmark = pytest.mark.timeout(30)

TIME = datetime(2026, 11, 30, 12)
VARIABLES = ["u", "v", "q", "t", "pres"]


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

        async def content():
            return body

        async def chunks(size):
            for start in range(0, len(body), size):
                yield body[start : start + size]

        yield SimpleNamespace(
            raise_for_status=lambda: None,
            json=content,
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
        (2, 30, 600),
        (3, -31, 600),
        (4, 31, -600),
    ]:
        # Identical-valued levels are distinct observations. Level times can lie
        # outside the window; only the report header decides inclusion.
        level = [(4086, drift), (7004, 85000), (10009, 1500), (12101, 280)]
        reports.append(
            [309052, _header(TIME + timedelta(minutes=minute), station) + level * 2]
        )
    replay.routes[_notice()["links"][0]["href"]] = json.dumps(reports).encode()
    source = WIS2ObsConv(cache=False, verbose=False)
    cache = Path(source.cache)
    frame = source([TIME, TIME], "t")
    assert frame["station"].tolist() == ["10001", "10001", "10002", "10002"]
    assert frame["observation_t"].tolist() == [280] * 4
    assert frame["report_time"].tolist() == [
        pd.Timestamp(TIME) + pd.Timedelta(minutes=m) for m in (-30, -30, 30, 30)
    ]
    assert frame["time"].tolist() == [
        pd.Timestamp(TIME) + pd.Timedelta(minutes=m) for m in (-40, -40, 40, 40)
    ]
    assert not cache.exists()


def test_wis2_pagination_corrections_and_retransmissions(replay):
    url = _notice()["links"][0]["href"]
    old = _notice("old", data_id="report", url=url)
    replay.routes[WIS2ObsConv.BASE_URL] = _page([old])
    replay.routes[url] = _surface(280)
    source = WIS2ObsConv(verbose=False)
    assert source(TIME, "t")["observation_t"].tolist() == [280]

    correction = _notice("correction-a", 5, "report")
    winner = _notice("correction-z", 5, "report", url)
    duplicate = _notice("retransmission", 6)
    failed_old = _notice("failed-old", 7, "failed-report")
    failed_new = _notice("failed-new", 8, "failed-report")
    after_cutoff = _notice("after-cutoff")
    after_cutoff["properties"]["pubtime"] = "2026-12-01T12:30:00.000001Z"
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
                "auto_decompress": True,
                "params": {
                    "f": "json",
                    "limit": 10000,
                    "topic": source.topic,
                    "sortby": "pubtime",
                    "datetime": "2026-11-30T08:30:00Z/2026-12-01T12:30:00Z",
                },
            },
        ),
        (next_url, {"params": None, "auto_decompress": True}),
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
        for host in ("127.0.0.1", "169.254.169.254", "[::1]", "[::ffff:127.0.0.1]"):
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
