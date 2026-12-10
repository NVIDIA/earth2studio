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

"""Live WIS2 conventional observations from the Canadian Global Replay service."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import json
import shutil
import uuid
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urljoin, urlsplit

import aiohttp
import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    atomic_write_bytes,
    datasource_cache_dir,
    obstore_fetch_to_cache,
    obstore_store_from_url,
    prep_data_inputs,
)
from earth2studio.data.utils_bufr import BUFR_DEPENDENCY_KEY
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    _conv_stream_schema,
    _validate_layout,
    assemble_frame,
    resolve_output_schema,
)
from earth2studio.data.utils_wis2 import decode_wis2
from earth2studio.lexicon.wis2 import WIS2ObsConvLexicon
from earth2studio.utils.imports import check_optional_dependencies
from earth2studio.utils.time import normalize_time_tolerance
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Times must not be NaT")
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo else stamp


def _bounds(value: TimeTolerance) -> tuple[pd.Timedelta, pd.Timedelta]:
    lower, upper = map(pd.Timedelta, normalize_time_tolerance(value))
    if pd.isna(lower) or pd.isna(upper) or lower > upper:
        raise ValueError("Time tolerance must have finite, ordered bounds")
    return lower, upper


def _notice_key(notice: dict[str, Any]) -> str:
    """Identity includes publication/content, never just a mutable payload URL."""
    props = notice["properties"]
    identity = {
        k: props.get(k)
        for k in ("data_id", "metadata_id", "pubtime", "integrity", "content")
    }
    identity["id"] = notice.get("id")
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _conventional(notice: dict[str, Any]) -> bool:
    props = notice["properties"]
    topic = props.get("topic", "")
    # Include GTS-to-WIS2 bulletins as well as native WIS2 topic hierarchies.
    heading = props.get("gts", {}).get("ttaaii", "")
    return any(
        family in topic
        for family in (
            "surface-based-observations",
            "upper-air",
            "aircraft",
            "aviation/metar",
        )
    ) or heading.startswith(("IS", "IO", "IU"))


@check_optional_dependencies(BUFR_DEPENDENCY_KEY)
class WIS2ObsConv:
    """Fetch WIS2 BUFR in the NNJA conventional schema using Earth2BUFR.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Closed report-time window, default +/-30 minutes. Profile levels are
        selected by their decoded report header, not their individual times.
    publication_tolerance : TimeTolerance, optional
        Publication search extension beyond the report window, default
        (-3 hours, +24 hours). Publication time is not observation time.
    as_of : datetime, optional
        UTC publication cutoff, default the start of each fetch.
    layout : {"wide", "long"}, optional
        Output layout, default "wide", suitable for HealDAv2.
    topic : str, optional
        Replay topic prefix, default "origin/a/wis2". A publisher-specific prefix
        reduces index traffic. Conventional families are selected locally.
    cache : bool, optional
        Retain payloads between calls, default True.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum simultaneous payload requests, default 16.
    async_timeout : float, optional
        Fetch deadline in seconds, default 600. In-flight payload work is drained
        before temporary cache cleanup, including on cancellation.
    retries : int, optional
        Request retries, default 3.
    index_timeout : float, optional
        Per-request HTTP timeout in seconds, default 120.
    max_pages : int, optional
        Maximum index requests per merged publication window, default 10000.
        Incomplete or non-advancing pagination raises instead of returning a subset.
    errors : {"warn", "raise"}, optional
        Individual payload failure handling, default "warn". Index errors always
        propagate. The decoder warns and skips unsupported BUFR templates.

    Notes
    -----
    Latest publication wins for each (metadata_id, data_id), with notification ID
    breaking publication-time ties. Exact repeated payloads are decoded once.
    Distinct profile levels are never deduplicated by their observation values.
    Quality mark 2 denotes unchecked observations; six-hour cycles and report
    types are assigned for NNJA compatibility. Humidity uses NCEP Tetens vapor
    pressure with measured station/level pressure, never mean sea-level pressure.
    An unavailable latest correction is skipped, without reviving its predecessor.

    Warning
    -------
    Global Replay is a rolling feed, not an archive or an assimilation QC service.
    Broad publication windows can contain many thousands of bulletins. Coverage
    depends on notification retention, producer links and supported BUFR templates.

    Note
    ----
    https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu
    """

    SOURCE_ID = "earth2studio.data.WIS2ObsConv"
    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA
    LEXICON = WIS2ObsConvLexicon
    lexicon = WIS2ObsConvLexicon
    BASE_URL = (
        "https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages/items"
    )

    def __init__(
        self,
        time_tolerance: TimeTolerance = np.timedelta64(30, "m"),
        publication_tolerance: TimeTolerance = (
            np.timedelta64(-3, "h"),
            np.timedelta64(24, "h"),
        ),
        as_of: datetime | None = None,
        layout: Literal["wide", "long"] = "wide",
        topic: str = "origin/a/wis2",
        cache: bool = True,
        verbose: bool = True,
        async_workers: int | None = None,
        async_timeout: float = 600,
        retries: int = 3,
        index_timeout: float = 120,
        max_pages: int = 10000,
        errors: Literal["warn", "raise"] = "warn",
    ) -> None:
        self.time_tolerance = _bounds(time_tolerance)
        self.publication_tolerance = _bounds(publication_tolerance)
        self.as_of = _utc(as_of) if as_of is not None else None
        self._layout = _validate_layout(layout)
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("topic must be a nonempty prefix")
        if errors not in ("warn", "raise"):
            raise ValueError("errors must be 'warn' or 'raise'")
        workers = 16 if async_workers is None else async_workers
        for name, value in (("async_workers", workers), ("max_pages", max_pages)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(retries) is not int or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        for name, deadline in (
            ("async_timeout", async_timeout),
            ("index_timeout", index_timeout),
        ):
            if not np.isfinite(deadline) or deadline <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.topic, self.errors, self.verbose = topic, errors, verbose
        self.max_concurrent_downloads, self.max_pages = workers, max_pages
        self.async_timeout, self.index_timeout, self.retries = (
            async_timeout,
            index_timeout,
            retries,
        )
        self._cache = cache
        self._tmp_cache_hash = uuid.uuid4().hex
        self._cleanup = _CleanupAfterLastCall(self)

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch synchronously; arguments and output match :meth:`fetch`."""
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch Arrow-backed conventional observations in SI units.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Requested report times. Naive datetimes are UTC.
        variable : str | list[str] | VariableArray
            Distinct variables from ``u``, ``v``, ``q``, ``t``, ``pres``.
        fields : str | list[str] | pa.Schema | None, optional
            Validated output projection, default all fields for the layout.

        Returns
        -------
        pd.DataFrame
            Conventional observations, with ``attrs["source"]`` identifying WIS2.
        """
        with self._cleanup:
            async with asyncio.timeout(self.async_timeout):
                return await self._fetch(time, variable, fields)

    async def _fetch(self, time: Any, variable: Any, fields: Any) -> pd.DataFrame:
        times, variables = prep_data_inputs(time, variable)
        times = sorted({_utc(t) for t in times})
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variable must contain distinct supported variables")
        for v in variables:
            if v not in self.LEXICON.VOCAB:
                raise KeyError(v)
        wide = _conv_stream_schema(variables, type(self).__name__)
        full = self.SCHEMA if self._layout == "long" else wide
        output = resolve_output_schema(full, fields, class_name=type(self).__name__)
        if len(set(output.names)) != len(output):
            raise ValueError("fields must be unique")
        cutoff = (
            self.as_of if self.as_of is not None else _utc(pd.Timestamp.now(tz="UTC"))
        )
        windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for t in times:
            lower = t + self.time_tolerance[0] + self.publication_tolerance[0]
            upper = min(
                cutoff, t + self.time_tolerance[1] + self.publication_tolerance[1]
            )
            if lower > upper:
                continue
            if windows and lower <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(upper, windows[-1][1]))
            else:
                windows.append((lower, upper))
        pieces: list[tuple[None, pa.Table]] = []
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.index_timeout, connect=10)
        ) as client:
            notices = {}
            for lower, upper in windows:
                for notice in await self._records(client, lower, upper):
                    notices[_notice_key(notice)] = notice
            # Resolve corrections before downloads, in explicit publication order.
            latest = {}
            for notice in sorted(
                notices.values(),
                key=lambda n: (_utc(n["properties"]["pubtime"]), str(n.get("id", ""))),
            ):
                props = notice["properties"]
                key = (
                    (props.get("metadata_id"), props["data_id"])
                    if props.get("data_id")
                    else (None, _notice_key(notice))
                )
                latest[key] = notice
            records = list(latest.values())
            stores: dict[str, Any] = {}
            seen: set[str] = set()

            async def load(notice: dict[str, Any]) -> tuple[str, pa.Table] | None:
                try:
                    path = await self._payload(client, notice, stores)
                    with open(path, "rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if digest in seen:
                        return None
                    rows = [
                        row
                        for row in decode_wis2(str(path))
                        if any(
                            t + self.time_tolerance[0]
                            <= _utc(row["report_time"])
                            <= t + self.time_tolerance[1]
                            for t in times
                        )
                        and any(
                            row.get(f"observation_{v}") is not None for v in variables
                        )
                    ]
                    table = pa.Table.from_pylist(rows, schema=wide)
                    seen.add(digest)
                    return digest, table
                except Exception as exc:
                    if self.errors == "raise":
                        raise
                    warnings.warn(
                        f"WIS2 notice {notice.get('id', _notice_key(notice))}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return None

            # Bounded task count; drain even on failure/cancellation before cleanup.
            for start in range(0, len(records), self.max_concurrent_downloads):
                tasks = [
                    asyncio.create_task(load(n))
                    for n in records[start : start + self.max_concurrent_downloads]
                ]
                group = asyncio.gather(*tasks, return_exceptions=True)
                try:
                    results = await asyncio.shield(group)
                finally:
                    await group
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                    if result is not None and result[1].num_rows:
                        pieces.append((None, result[1]))
        # Stack once so long output preserves requested variable order globally.
        if pieces:
            pieces = [(None, pa.concat_tables([table for _, table in pieces]))]
        frame = assemble_frame(
            pieces,
            self._layout,
            variables,
            self.SCHEMA,
            output,
            self.SOURCE_ID,
            long_transform=lambda _, table: table.cast(self.SCHEMA),
        )
        if self.verbose:
            logger.info(f"[{self.SOURCE_ID}] returned {len(frame)} rows")
        return frame

    async def _records(
        self, client: aiohttp.ClientSession, lower: pd.Timestamp, upper: pd.Timestamp
    ) -> list[dict[str, Any]]:
        """Page bounded publication intervals, splitting Elasticsearch's 10k cap."""
        pending = [(lower, upper)]
        records: dict[str, dict[str, Any]] = {}
        calls = 0
        while pending:
            start, end = pending.pop()
            # Replay includes the entire final second for second-precision bounds.
            # Query a superset and apply the exact closed bounds locally.
            query_start = start.floor("s")
            query_end = end.floor("s") + pd.Timedelta(seconds=1)
            params: dict[str, Any] | None = {
                "f": "json",
                "limit": 10000,
                "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
                "topic": self.topic,
                "sortby": "pubtime",
            }
            url = self.BASE_URL
            seen_pages: set[tuple[str, ...]] = set()
            seen_notices: set[str] = set()
            seen_urls: set[str] = set()
            count, expected = 0, None
            previous = query_start
            while True:
                calls += 1
                if calls > self.max_pages:
                    raise RuntimeError(
                        "WIS2 index exceeded max_pages; result is incomplete"
                    )

                async def request() -> dict[str, Any]:
                    async with client.get(url, params=params) as response:
                        response.raise_for_status()
                        return await response.json()

                page = await async_retry(
                    request,
                    retries=self.retries,
                    exceptions=(aiohttp.ClientError, TimeoutError),
                )
                features = page["features"]
                matched = page.get("numberMatched")
                if matched is not None:
                    if type(matched) is not int or matched < 0:
                        raise RuntimeError("Invalid WIS2 numberMatched")
                    if expected is not None and expected != matched:
                        raise RuntimeError(
                            "WIS2 index changed during pagination; retry the fetch"
                        )
                    expected = matched
                if expected is not None and expected > 10000:
                    midpoint = start + (end - start) / 2
                    if (
                        midpoint <= start
                        or midpoint >= end
                        or end - start <= pd.Timedelta(seconds=1)
                    ):
                        raise RuntimeError(
                            "WIS2 publication instant exceeds the pagination limit"
                        )
                    pending.extend(((midpoint, end), (start, midpoint)))
                    break
                if page.get("numberReturned", len(features)) != len(features):
                    raise RuntimeError(
                        "WIS2 numberReturned does not match its features"
                    )
                signature = tuple(_notice_key(n) for n in features)
                if len(set(signature)) != len(signature):
                    raise RuntimeError(
                        "WIS2 index repeated notifications within a page"
                    )
                if features and signature in seen_pages:
                    raise RuntimeError("WIS2 index repeated a page")
                if seen_notices.intersection(signature):
                    raise RuntimeError("WIS2 index repeated notifications across pages")
                seen_notices.update(signature)
                seen_pages.add(signature)
                for notice in features:
                    stamp = _utc(notice["properties"]["pubtime"])
                    # Elasticsearch sorts dates at millisecond precision, while
                    # the returned notification can contain microseconds.
                    ordered = stamp.floor("ms") >= previous.floor("ms")
                    if not query_start <= stamp < query_end or not ordered:
                        raise RuntimeError(
                            "WIS2 index did not honor publication bounds/order"
                        )
                    previous = stamp
                    if start <= stamp <= end and _conventional(notice):
                        records[_notice_key(notice)] = notice
                count += len(features)
                links = [
                    link["href"]
                    for link in page.get("links", [])
                    if link.get("rel") == "next"
                ]
                if len(links) > 1:
                    raise RuntimeError("WIS2 index supplied multiple next pages")
                if expected is not None and count > expected:
                    raise RuntimeError("WIS2 pagination exceeded numberMatched")
                if not links:
                    if expected is not None and count != expected:
                        raise RuntimeError("WIS2 pagination ended before numberMatched")
                    if expected is None and len(features) >= 10000:
                        raise RuntimeError(
                            "WIS2 full page has no completeness information"
                        )
                    break
                if not features or expected is not None and count >= expected:
                    raise RuntimeError("WIS2 index supplied an inconsistent next page")
                url = urljoin(url, links[0])
                if url in seen_urls:
                    raise RuntimeError("WIS2 index repeated a next-page link")
                seen_urls.add(url)
                params = None
        return list(records.values())

    async def _payload(
        self,
        client: aiohttp.ClientSession,
        notice: dict[str, Any],
        stores: dict[str, Any],
    ) -> Path:
        directory = Path(self.cache)
        directory.mkdir(parents=True, exist_ok=True)
        key = _notice_key(notice)
        path = directory / (key + ".bufr")
        if path.is_file():
            return path
        content = notice["properties"].get("content") or {}
        encoding = content.get("encoding", "").lower()
        if encoding in ("base64", "gzip", "base64+gzip", "gzip+base64"):
            data = base64.b64decode(content["value"], validate=True)
            if encoding != "base64" or data.startswith(b"\x1f\x8b"):
                data = gzip.decompress(data)
            atomic_write_bytes(path, data)
            return path
        links = [
            link
            for link in notice.get("links", [])
            if link.get("rel") in ("canonical", "update") and link.get("href")
        ]
        if not links:
            raise ValueError("No embedded payload or canonical/update link")
        # A correction's update link takes precedence; canonical is a fallback.
        links.sort(key=lambda link: link["rel"] != "update")
        failure: Exception | None = None
        for link in links:
            try:
                url = link["href"]
                parsed = urlsplit(url)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    raise ValueError(f"Unsupported WIS2 payload URL: {url}")
                if parsed.query:
                    # HttpStore object keys cannot preserve signed URL queries.
                    async def request() -> bytes:
                        async with client.get(url) as response:
                            response.raise_for_status()
                            return await response.read()

                    data = await async_retry(
                        request,
                        retries=self.retries,
                        exceptions=(aiohttp.ClientError, TimeoutError),
                    )
                else:
                    origin = f"{parsed.scheme}://{parsed.netloc}"
                    if origin not in stores:
                        stores[origin] = obstore_store_from_url(
                            origin,
                            client_options={
                                "timeout": f"{self.index_timeout}s",
                                "connect_timeout": "10s",
                                "allow_http": "true",
                            },
                            retry_config={
                                "max_retries": self.retries,
                                "retry_timeout": timedelta(seconds=self.index_timeout),
                            },
                        )
                    # Keep the transport object separate: overlapping fetches must
                    # never observe a gzip object as an already-normalized BUFR.
                    raw_key = key + "." + hashlib.sha256(url.encode()).hexdigest()
                    raw_path = await obstore_fetch_to_cache(
                        stores[origin],
                        unquote(parsed.path.lstrip("/")),
                        str(directory),
                        cache_key=raw_key,
                        atomic=True,
                    )
                    data = Path(raw_path).read_bytes()
                if data.startswith(b"\x1f\x8b"):
                    data = gzip.decompress(data)
                atomic_write_bytes(path, data)
                return path
            except Exception as exc:
                failure = exc
        if failure is not None:
            raise failure
        raise ValueError("No usable WIS2 payload link")

    def cleanup(self) -> None:
        """Remove temporary payloads after the last overlapping fetch finishes."""
        if not self._cache:
            shutil.rmtree(self.cache, ignore_errors=True)

    @property
    def cache(self) -> str:
        """Persistent or per-instance temporary payload cache directory."""
        return datasource_cache_dir("wis2", self._cache, self._tmp_cache_hash)

    @classmethod
    def available(cls, time: datetime | np.datetime64) -> bool:
        """Check for conventional notifications within 30 minutes of publication.

        Parameters
        ----------
        time : datetime | np.datetime64
            UTC publication time, not a decoded observation time.

        Returns
        -------
        bool
            Whether candidate notifications exist. Payload availability and
            supported decoded observations are not guaranteed; index errors raise.
        """
        stamp = _utc(time)

        async def probe() -> bool:
            """Query the replay index within the bounded publication interval."""
            source = cls(verbose=False)
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=source.index_timeout)
            ) as client:
                return bool(
                    await source._records(
                        client,
                        stamp - pd.Timedelta(minutes=30),
                        stamp + pd.Timedelta(minutes=30),
                    )
                )

        return _sync_async(probe)
