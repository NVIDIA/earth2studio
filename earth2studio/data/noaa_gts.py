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

"""NOAA's incoming GTS BUFR, projected onto the NCEP conventional schema."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import multiprocessing
import shutil
import uuid
import warnings
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import aiohttp
import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    datasource_cache_dir,
    gather_with_concurrency,
    obstore_fetch_to_cache,
    obstore_store_from_url,
    prep_data_inputs,
)
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    _conv_stream_schema,
    _validate_layout,
    assemble_frame,
    resolve_output_schema,
    to_dataframe,
)
from earth2studio.lexicon.noaa_gts import NOAAGTSObsConvLexicon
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


@dataclass(frozen=True)
class _BulletinTask:
    """One immutable download/decode task from the receipt index."""

    key: str


async def _gather(coros: list[Any], workers: int) -> list[Any]:
    """Drain cancelled/failed work before closing sessions or removing cache."""

    async def capture(coro: Any) -> Any:
        try:
            return await coro
        except BaseException as exc:
            return exc

    tasks = [asyncio.create_task(capture(coro)) for coro in coros]
    group = asyncio.create_task(gather_with_concurrency(tasks, max_workers=workers))
    try:
        results = await asyncio.shield(group)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await group


class NOAAGTSObsConv:
    """Fetch conventional BUFR from NOAA's international incoming GTS index.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Closed *decoded report-time* window, default +/-10 minutes. Entire
        sounding profiles are retained, including levels outside this window.
    receipt_tolerance : TimeTolerance, optional
        Additional index search bounds relative to the observation window,
        default (-3 hours, +24 hours). Index time is receipt, not observation
        time. Reports arriving outside these bounds cannot be discovered.
    as_of : datetime, optional
        Receipt cutoff in UTC. Defaults to the start of each fetch.
    layout : {"long", "wide"}, optional
        GDAS-compatible layout, default "long".
    cache : bool, optional
        Retain downloaded bulletins in the Earth2Studio cache, default True.
    async_workers : int, optional
        Maximum simultaneous payload downloads, default 16. BUFR decoding remains
        serialized because ecCodes uses process-global state.
    decode_workers : int, optional
        Separate decoder processes, default 1 (decode in the current process).
        Use more than one to isolate ecCodes state while decoding concurrently.
    errors : {"warn", "raise"}, optional
        Unsupported/invalid BUFR and expired download handling, default "warn".
        Index failures always raise, including pagination exhaustion.
    max_pages : int, optional
        Safety limit per exact index query (50 records/page), default 10000. Hitting
        it raises rather than returning an apparently complete partial result.
    verbose : bool, optional
        Log returned row counts, default True.
    async_timeout : float, optional
        Overall fetch deadline in seconds, default 600.
    retries : int, optional
        Retries for failed index requests, default 3. Payload transport also
        retries transient HTTP failures through obstore.
    index_timeout : float, optional
        Per-request index timeout in seconds, default 180.

    Notes
    -----
    Requires ecCodes (the ``data`` extra). The public schema, field selection, SI units
    and async interface match NomadsGDASObsConv; the observations do **not** have
    NCEP event stacks, bias corrections or assimilation QC. Compatibility quality
    marks and cycle_time are null: no NCEP processing has taken place.
    Native quality flags are not translated. Apply independent QC before use.

    Supported templates: SYNOP 307080/090/091/092/096; marine 308009/315008/009;
    TEMP 309052/056/057; aircraft 311001/008/009/010; selected height-coordinate
    profiler structures. TAC, CREX, satellite, radiometer and unknown/local
    templates are rejected. Classification uses descriptors, not heading alone.
    For 311010, only the primary meteorological report is used; the subsequent
    turbulence-event series is not interpreted as additional weather reports.

    Mass and wind become separate typed rows. Surface pressure is never replaced
    by MSLP. Specific humidity uses reported q, mixing ratio, or Bolton liquid-
    water saturation from dewpoint/RH and pressure. Heights retain encoded
    geopotential metres where supplied; aircraft
    use a standard-atmosphere pressure approximation only for encoded pressure
    altitude. Height-only profilers retain null pressure. Missing geometry remains
    null and may be rejected by downstream models. Sounding drift is preserved.
    Temperature is sensible temperature, whereas PrepBUFR can contain virtual
    temperature. Report types are documented compatibility mappings, not native
    NCEP assignments; ambiguous aircraft subtypes retain a null type.

    NOAA does not expose snapshot pagination or reliable time-range filtering.
    This reader seeks the receipt-time boundary, then fetches overlapping pages
    with eight concurrent requests and exact conventional-family filters.
    Concurrent index changes can still cause gaps. Index retention
    exceeds payload retention; neither global completeness nor archive replay is
    guaranteed. Identical bytes/rows are deduplicated, but cross-feed physical
    matching, TAC/BUFR reconciliation and correction adjudication are not done.
    Raw GTS records do not carry WIS2 dataset policy metadata.

    Only attrs['source'] is set; fetch_dataframe supplies request_time.

    Note
    ----
    - https://wis2node.globaldata.nws.noaa.gov/collections/gtsdata
    - https://www.emc.ncep.noaa.gov/mmb/data_processing/prepbufr.doc/table_2.htm

    Warning
    -------
    Broad windows can download thousands of complete BUFR bulletins. This is a
    rolling incoming feed, not a complete or quality-controlled GDAS replacement.

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu provider:noaa
    """

    SOURCE_ID = "earth2studio.data.NOAAGTSObsConv"
    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA
    LEXICON = NOAAGTSObsConvLexicon
    lexicon = NOAAGTSObsConvLexicon
    BASE_URL = "https://wis2node.globaldata.nws.noaa.gov"

    def __init__(
        self,
        time_tolerance: TimeTolerance = np.timedelta64(10, "m"),
        receipt_tolerance: TimeTolerance = (
            np.timedelta64(-3, "h"),
            np.timedelta64(24, "h"),
        ),
        as_of: datetime | None = None,
        layout: Literal["long", "wide"] = "long",
        cache: bool = True,
        errors: Literal["warn", "raise"] = "warn",
        max_pages: int = 10000,
        verbose: bool = True,
        async_workers: int | None = None,
        decode_workers: int = 1,
        async_timeout: float = 600,
        retries: int = 3,
        index_timeout: float = 180,
    ) -> None:
        self.time_tolerance = _bounds(time_tolerance)
        self.receipt_tolerance = _bounds(receipt_tolerance)
        self.as_of = _utc(as_of) if as_of is not None else None
        self._layout = _validate_layout(layout)
        if errors not in ("warn", "raise"):
            raise ValueError("errors must be 'warn' or 'raise'")
        for name, value in (
            ("max_pages", max_pages),
            ("async_workers", 16 if async_workers is None else async_workers),
            ("decode_workers", decode_workers),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self._cache, self.errors = cache, errors
        self._tmp_cache_hash = uuid.uuid4().hex
        self._cleanup = _CleanupAfterLastCall(self)
        self.max_pages, self.verbose = max_pages, verbose
        self.max_concurrent_downloads = 16 if async_workers is None else async_workers
        self.decode_workers = decode_workers
        for name, deadline in (
            ("async_timeout", async_timeout),
            ("index_timeout", index_timeout),
        ):
            if not np.isfinite(deadline) or deadline <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(retries) is not int or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        self.async_timeout, self.index_timeout, self.retries = (
            async_timeout,
            index_timeout,
            retries,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch observations synchronously.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            UTC report times; naive datetimes are interpreted as UTC.
        variable : str | list[str] | VariableArray
            Variables from the source lexicon.
        fields : str | list[str] | pa.Schema | None, optional
            Output projection, default all schema fields.

        Returns
        -------
        pd.DataFrame
            Arrow-backed conventional observations in SI units.
        """
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch observations asynchronously.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            UTC report times; full profiles use report-header selection.
        variable : str | list[str] | VariableArray
            Variables from the source lexicon.
        fields : str | list[str] | pa.Schema | None, optional
            Output projection, default all schema fields.

        Returns
        -------
        pd.DataFrame
            Arrow-backed conventional observations in SI units.
        """
        with self._cleanup:
            async with asyncio.timeout(self.async_timeout):
                return await self._fetch(time, variable, fields)

    async def _fetch(self, time: Any, variable: Any, fields: Any) -> pd.DataFrame:
        times, variables = prep_data_inputs(time, variable)
        times = [_utc(t) for t in times]
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variable must contain distinct supported variables")
        for v in variables:
            if v not in self.LEXICON.VOCAB:
                raise KeyError(v)
        schema = _conv_stream_schema(variables, type(self).__name__)
        output = resolve_output_schema(
            self.SCHEMA if self._layout == "long" else schema,
            fields,
            class_name=type(self).__name__,
        )
        if len(set(output.names)) != len(output):
            raise ValueError("fields must be unique")
        pieces = []
        if times:
            try:
                importlib.import_module("eccodes")
            except ImportError as exc:
                raise ImportError(
                    "NOAAGTSObsConv requires the data extra (ecCodes)"
                ) from exc
            cutoff = self.as_of or _utc(pd.Timestamp.now(tz="UTC"))
            windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
            for t in sorted(times):
                lower = t + self.time_tolerance[0] + self.receipt_tolerance[0]
                upper = min(
                    cutoff, t + self.time_tolerance[1] + self.receipt_tolerance[1]
                )
                if lower > upper:
                    continue
                if windows and lower <= windows[-1][1]:
                    windows[-1] = (windows[-1][0], max(upper, windows[-1][1]))
                else:
                    windows.append((lower, upper))
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.index_timeout, connect=10)
            ) as client:
                indexed = {}
                for lower, upper in windows:
                    for record in await self._records(client, lower, upper):
                        indexed[record["s3_obj"]] = record
                records = list(indexed.values())
            if not records:
                return to_dataframe(output.empty_table(), output, self.SOURCE_ID)
            with ExitStack() as stack:
                directory = Path(self.cache)
                pool = (
                    stack.enter_context(
                        ProcessPoolExecutor(
                            max_workers=self.decode_workers,
                            mp_context=multiprocessing.get_context("spawn"),
                        )
                    )
                    if self.decode_workers > 1
                    else None
                )
                directory.mkdir(parents=True, exist_ok=True)
                store = obstore_store_from_url(
                    self.BASE_URL,
                    client_options={"timeout": "60s", "connect_timeout": "10s"},
                    retry_config={
                        "max_retries": self.retries,
                        "retry_timeout": timedelta(seconds=180),
                    },
                )
                semaphore, decode_lock, seen = (
                    asyncio.Semaphore(self.max_concurrent_downloads),
                    asyncio.Lock(),
                    set(),
                )

                async def load(task: _BulletinTask) -> None:
                    """Download one resource and append its selected wide rows."""
                    key = task.key.lstrip("/")
                    try:
                        if not key.startswith(
                            "wis2-data/incoming/"
                        ) or ".." in key.split("/"):
                            raise ValueError(f"Unexpected NOAA object key: {key}")
                        async with semaphore:
                            path = await obstore_fetch_to_cache(
                                store, key, str(directory), atomic=True
                            )
                        digest = _digest(path)
                        if digest in seen:
                            return
                        seen.add(digest)
                        # ecCodes definitions/cache are process-global. Keep
                        # decoding serialized while overlapping HTTP I/O.
                        if pool is None:
                            async with decode_lock:
                                rows = self._decode(path)
                        else:
                            (
                                rows,
                                failures,
                            ) = await asyncio.get_running_loop().run_in_executor(
                                pool, _decode_worker, str(path)
                            )
                            for message in failures:
                                self._failure(message, ValueError(message))
                        rows = [
                            r
                            for r in rows
                            if any(
                                t + self.time_tolerance[0]
                                <= r["report_time"]
                                <= t + self.time_tolerance[1]
                                for t in times
                            )
                            and any(
                                r.get(f"observation_{v}") is not None for v in variables
                            )
                        ]
                        if rows:
                            pieces.append(
                                (None, pa.Table.from_pylist(rows, schema=schema))
                            )
                    except BrokenProcessPool:
                        raise
                    except Exception as exc:
                        self._failure(f"{key}: {exc}", exc)

                # Bound both downloads and the number of outstanding tasks.
                batch_size = max(32, 4 * self.max_concurrent_downloads)
                for start in range(0, len(records), batch_size):
                    await _gather(
                        [
                            load(_BulletinTask(r["s3_obj"]))
                            for r in records[start : start + batch_size]
                        ],
                        batch_size,
                    )
                    if self.verbose and (start // batch_size) % 10 == 0:
                        logger.info(
                            f"[{self.SOURCE_ID}] processed {min(start + batch_size, len(records))}/{len(records)} bulletins"
                        )
        full_schema = self.SCHEMA if self._layout == "long" else schema
        frame = assemble_frame(
            pieces, self._layout, variables, self.SCHEMA, full_schema, self.SOURCE_ID
        )
        frame = frame.drop_duplicates().sort_values(
            ["report_time", "station", "type", "pres"], na_position="last"
        )
        table = pa.Table.from_pandas(frame, schema=full_schema, preserve_index=False)
        frame = to_dataframe(table, output, self.SOURCE_ID)
        if self.verbose:
            logger.info(f"[{self.SOURCE_ID}] returned {len(frame)} rows")
        return frame

    def _failure(self, message: str, exc: Exception) -> None:
        if self.errors == "raise":
            raise exc
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def cleanup(self) -> None:
        """Remove the temporary cache after the last overlapping fetch finishes."""
        if not self._cache:
            shutil.rmtree(self.cache, ignore_errors=True)

    @property
    def cache(self) -> str:
        """Return the persistent or per-instance temporary cache directory."""
        return datasource_cache_dir("noaa_gts", self._cache, self._tmp_cache_hash)

    @classmethod
    def available(cls, time: datetime | np.datetime64) -> bool:
        """Check for indexed bulletins near a UTC receipt time.

        Parameters
        ----------
        time : datetime | np.datetime64
            Receipt time to check within ten minutes.

        Returns
        -------
        bool
            Whether the index contains candidates. Does not guarantee a matching
            decoded observation or that the payload has not expired.
        """
        stamp = _utc(time)

        async def probe() -> bool:
            source = cls(verbose=False)
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=180)
            ) as client:
                return bool(
                    await source._records(
                        client,
                        stamp - pd.Timedelta(minutes=10),
                        stamp + pd.Timedelta(minutes=10),
                    )
                )

        return _sync_async(probe)

    async def _records(
        self, client: aiohttp.ClientSession, lower: pd.Timestamp, upper: pd.Timestamp
    ) -> list[dict[str, Any]]:
        semaphore = asyncio.Semaphore(8)

        async def scan(filters: dict[str, str]) -> list[dict[str, Any]]:
            calls = 0
            records: dict[str, dict[str, Any]] = {}
            signatures: set[tuple[str, ...]] = set()

            async def page(offset: int) -> list[dict[str, Any]]:
                nonlocal calls
                calls += 1
                if calls > self.max_pages:
                    raise RuntimeError(f"NOAA {filters} index exceeded max_pages")
                async with semaphore:

                    async def request() -> list[dict[str, Any]]:
                        async with client.get(
                            self.BASE_URL + "/collections/gtsdata/items",
                            params={
                                "f": "json",
                                "limit": 50,
                                "offset": offset,
                                "sortby": "-time",
                                **filters,
                            },
                        ) as response:
                            response.raise_for_status()
                            return (await response.json())["features"]

                    features = await async_retry(
                        request,
                        retries=self.retries,
                        exceptions=(aiohttp.ClientError, TimeoutError),
                    )
                stamps = [f["properties"]["time"] for f in features]
                if stamps != sorted(stamps, reverse=True):
                    raise RuntimeError("NOAA index did not honor descending time sort")
                return features

            def stamp(feature: dict[str, Any]) -> pd.Timestamp:
                return pd.Timestamp(
                    datetime.strptime(feature["properties"]["time"], "%Y%m%d%H%M%SZ")
                )

            first = await page(0)
            if not first or stamp(first[0]) < lower:
                return []
            offset = 0
            if stamp(first[-1]) > upper:
                # Exponential bracket then binary seek: no walk through newer history.
                left, right = 0, 50
                while True:
                    probe = await page(right)
                    if not probe or stamp(probe[-1]) <= upper:
                        break
                    left, right = right, right * 2
                while right - left > 50:
                    mid = (left + right) // 2
                    probe = await page(mid)
                    if probe and stamp(probe[-1]) > upper:
                        left = mid
                    else:
                        right = mid
                offset = max(0, left - 50)
            # Overlapping batches, bounded globally to eight HTTP requests.
            while True:
                width = min(8, self.max_pages - calls)
                if width < 1:
                    raise RuntimeError(f"NOAA {filters} index exceeded max_pages")
                pages = await _gather([page(offset + 40 * i) for i in range(width)], 8)
                for features in pages:
                    if not features:
                        return list(records.values())
                    signature = tuple(str(f["id"]) for f in features)
                    if signature in signatures:
                        # Live inserts can repeat a page; bounded offsets still advance.
                        continue
                    signatures.add(signature)
                    for feature in features:
                        if lower <= stamp(feature) <= upper:
                            records[str(feature["id"])] = feature["properties"]
                    if stamp(features[-1]) < lower:
                        return list(records.values())
                offset += 40 * width

        # NOAA supports exact property filters, not prefix/range predicates.
        # Enumerate conventional IU subtypes instead of downloading satellite pages.
        filters = [{"t1t2": family} for family in ("IS", "IO")]
        filters += [
            {"t1t2": "IU", "a1a2": a + b}
            for a in "APSD"
            for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        ]
        filters.append({"t1t2": "IU", "a1a2": "KN"})
        groups = await _gather([scan(f) for f in filters], len(filters))
        return list({r["s3_obj"]: r for group in groups for r in group}.values())

    def _decode(self, path: str | Path) -> list[dict[str, Any]]:
        try:
            import eccodes as ec
        except ImportError as exc:
            raise ImportError(
                "NOAAGTSObsConv requires the data extra (ecCodes)"
            ) from exc
        rows = []
        with open(path, "rb") as stream:
            found = False
            while (message := ec.codes_bufr_new_from_file(stream)) is not None:
                found = True
                try:
                    try:
                        _classification(
                            set(
                                map(
                                    int,
                                    ec.codes_get_array(
                                        message, "unexpandedDescriptors"
                                    ),
                                )
                            )
                        )
                    except ValueError as exc:
                        self._failure(f"{path}: {exc}", exc)
                        continue
                    ec.codes_set(message, "unpack", 1)
                    for subset, entries in enumerate(_message_entries(ec, message), 1):
                        try:
                            rows.extend(_subset(ec, message, entries))
                        except Exception as exc:
                            self._failure(f"{path}, subset {subset}: {exc}", exc)
                finally:
                    ec.codes_release(message)
            if not found:
                raise ValueError("No BUFR messages (TAC/CREX/NIL unsupported)")
        return rows


def _decode_worker(path: str) -> tuple[list[dict[str, Any]], list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        rows = NOAAGTSObsConv(verbose=False)._decode(path)
    return rows, [str(w.message) for w in caught]


def _digest(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Descriptor semantics, not ecCodes display names (several names are ambiguous).
_FIELDS = {
    12001: "t",
    12101: "t",
    12003: "td",
    12103: "td",
    13001: "q",
    13002: "r",
    13003: "rh",
    11001: "direction",
    11002: "speed",
    11003: "u",
    11004: "v",
    7004: "pres",
    10004: "pres",
    10009: "elev",
    7009: "elev",
    5001: "lat",
    5002: "lat",
    6001: "lon",
    6002: "lon",
    5015: "dlat",
    6015: "dlon",
    4086: "dt",
    8042: "significance",
    4001: "year",
    4002: "month",
    4003: "day",
    4004: "hour",
    4005: "minute",
    4006: "second",
    7010: "altitude",
    7002: "geometric_altitude",
    7030: "station_elev",
    7001: "station_elev",
    1001: "block",
    1002: "number",
    1005: "station",
    1011: "station",
    1008: "station",
    1006: "flight_number",
    1087: "station",
    2003: "equipment",
}


def _entries(ec: Any, h: int) -> Iterator[tuple[int, Any]]:
    iterator = ec.codes_bufr_keys_iterator_new(h)
    try:
        while ec.codes_bufr_keys_iterator_next(iterator):
            key = ec.codes_bufr_keys_iterator_get_name(iterator)
            if "->" in key:
                continue
            try:
                code = int(ec.codes_get(h, key + "->code"))
            except ec.CodesInternalError:
                continue
            value = ec.codes_get(h, key)
            if isinstance(value, str):
                value = value.strip() or None
            elif not np.isfinite(value) or abs(value) >= 1e9:
                value = None
            yield code, value
    finally:
        ec.codes_bufr_keys_iterator_delete(iterator)


def _pressure(height: float | None) -> float | None:
    if height is None or not -500 <= height <= 32000:
        return None
    if height <= 11000:
        return 101325 * (1 - 0.0065 * height / 288.15) ** 5.25588
    if height <= 20000:
        return 22632.06 * np.exp(-(height - 11000) / 6341.62)
    return 5474.89 * (216.65 / (216.65 + 0.001 * (height - 20000))) ** 34.1632


def _classification(
    templates: set[int],
) -> tuple[str, tuple[int | None, int | None], str]:
    types: tuple[int | None, int | None]
    if templates & {307080, 307090, 307091, 307092, 307096}:
        family, types, kind = "ADPSFC", (181, 281), "surface"
    elif templates & {308009, 315008, 315009}:
        family, types, kind = "SFCSHP", (180, 280), "surface"
    elif templates & {309052, 309056, 309057}:
        family, types, kind = "ADPUPA", (120, 220), "sounding"
    elif templates & {311001, 311008, 311009, 311010}:
        family, types, kind = "AIRCFT", (None, None), "aircraft"
    elif 321022 in templates or {7007, 11001, 11002, 2003} <= templates:
        family, types, kind = "PROFLR", (None, 223), "profiler"
    else:
        raise ValueError(f"Unsupported BUFR descriptors: {sorted(templates)}")
    return family, types, kind


def _message_entries(ec: Any, h: int) -> list[list[tuple[int, Any]]]:
    """Read compressed/uncompressed subsets without repeated whole-message unpack."""
    count = ec.codes_get(h, "numberOfSubsets")
    compressed = ec.codes_get(h, "compressedData")
    subsets: list[list[tuple[int, Any]]] = [[] for _ in range(count)]
    index = -1
    iterator = ec.codes_bufr_keys_iterator_new(h)
    try:
        while ec.codes_bufr_keys_iterator_next(iterator):
            key = ec.codes_bufr_keys_iterator_get_name(iterator)
            if key == "subsetNumber":
                index += 1
                continue
            if "->" in key:
                continue
            try:
                code = int(ec.codes_get(h, key + "->code"))
            except ec.CodesInternalError:
                continue
            if code not in _FIELDS and code != 7007:
                continue
            values = ec.codes_get_array(h, key)
            if compressed:
                if len(values) not in (1, count):
                    raise ValueError(f"Unexpected compressed array size for {key}")
                targets: range | tuple[int, ...] = range(count)
            else:
                if not 0 <= index < count or len(values) != 1:
                    raise ValueError(f"Invalid uncompressed subset for {key}")
                targets = (index,)
            for i in targets:
                value = values[i if compressed and len(values) > 1 else 0]
                if isinstance(value, str):
                    value = value.strip() or None
                elif not np.isfinite(value) or abs(value) >= 1e9:
                    value = None
                subsets[i].append((code, value))
    finally:
        ec.codes_bufr_keys_iterator_delete(iterator)
    return subsets


def _subset(
    ec: Any, h: int, entries: list[tuple[int, Any]] | None = None
) -> list[dict[str, Any]]:
    templates = set(map(int, ec.codes_get_array(h, "unexpandedDescriptors")))
    family, types, kind = _classification(templates)
    header: dict[str, Any] = {}
    levels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    pending: dict[str, Any] = {}
    for code, value in _entries(ec, h) if entries is None else entries:
        if 311010 in templates and code == 4001 and "year" in header:
            # The second date begins the replicated turbulence-event series,
            # not another primary aircraft observation (WMO sequence 311010).
            break
        if kind == "surface" and code in (7004, 10009, 7009):
            continue
        name = _FIELDS.get(code)
        if kind == "sounding" and code in (4086, 8042):
            pending[_FIELDS[code]] = value
            continue
        starts = (
            (kind == "sounding" and code == 7004)
            or (kind == "profiler" and code == 7007)
            or (
                kind == "aircraft"
                and bool(templates & {311008, 311009})
                and code == 7010
            )
        )
        if starts:
            current = dict(pending)
            pending.clear()
            coordinate = {
                "sounding": "pres",
                "profiler": "elev",
                "aircraft": "altitude",
            }[kind]
            current[coordinate] = value
            levels.append(current)
            continue
        if name is None:
            continue
        target = current if current is not None else header
        if name in target:
            if kind == "surface":
                # Qualified surface templates: ordinary observations precede
                # statistics, additional averaging periods and standard levels.
                continue
            raise ValueError(f"Ambiguous repeated {name} in {kind} group")
        target[name] = value
    if kind == "surface" or (kind == "aircraft" and not templates & {311008, 311009}):
        levels = [header.copy()]
    else:
        levels = [g for g in levels if any(k in g for k in ("t", "speed", "u", "v"))]
    if kind == "profiler" and header.get("equipment") != 6:
        types = (None, None)
    parts: list[Any] = [
        header.get(k) for k in ("year", "month", "day", "hour", "minute")
    ]
    if any(v is None for v in parts):
        if not any(
            level.get(k) is not None
            for level in levels
            for k in ("t", "q", "speed", "u", "v", "pres")
        ):
            return []  # NIL/missing subsets have no usable observation to date.
        raise ValueError("Missing decoded report time")
    report_time = pd.Timestamp(
        datetime(
            int(parts[0]),
            int(parts[1]),
            int(parts[2]),
            int(parts[3]),
            int(parts[4]),
            int(header.get("second") or 0),
        )
    )
    station = header.get("station") or header.get("flight_number")
    if (
        station is None
        and header.get("block") is not None
        and header.get("number") is not None
    ):
        station = f"{int(header['block']):02d}{int(header['number']):03d}"
    rows = []
    for level in levels:
        lat, lon = level.get("lat", header.get("lat")), level.get(
            "lon", header.get("lon")
        )
        if lat is None or lon is None:
            continue
        lat += level.get("dlat") or 0
        lon += level.get("dlon") or 0
        if not -90 <= lat <= 90 or not -360 <= lon <= 360:
            continue
        pressure = level.get("pres")
        height = level.get("elev")
        if kind == "surface":
            # Standard-pressure geopotential pairs are not measurement heights.
            height = header.get("station_elev")
        if kind == "aircraft":
            height = level.get("altitude", level.get("geometric_altitude"))
            # Generic 007002 height is not necessarily pressure altitude.
            pressure = (
                pressure if pressure is not None else _pressure(level.get("altitude"))
            )
        if pressure is not None and pressure <= 0:
            pressure = None
        significance = level.get("significance") or 0
        surface = kind == "surface" or (
            kind == "sounding" and bool(int(significance) & (1 << 17))
        )
        cat = 0 if surface else (1 if int(significance) & (1 << 16) else None)
        values = _values(level, pressure)
        if surface and pressure is not None and pressure >= 50000:
            values["pres"] = pressure
        common = dict(
            time=report_time + pd.Timedelta(seconds=level.get("dt") or 0),
            report_time=report_time,
            cycle_time=None,
            pres=pressure,
            elev=height,
            level_cat=cat,
            lat=lat,
            lon=lon % 360,
            report_lat=header.get("lat"),
            report_lon=header["lon"] % 360 if header.get("lon") is not None else None,
            station=str(station) if station is not None else None,
            station_elev=header.get("station_elev"),
            pressure_quality=None,
        )
        common["class"] = family
        for typ, variables in zip(types, (("t", "q", "pres"), ("u", "v"))):
            if kind == "profiler" and "t" in variables:
                continue
            row = dict(common, type=typ)
            for v in variables:
                if values.get(v) is not None and np.isfinite(values[v]):
                    row[f"observation_{v}"] = values[v]
                    row[f"quality_{v}"] = None
            if any(f"observation_{v}" in row for v in variables):
                rows.append(row)
    return rows


def _values(level: dict[str, Any], pressure: float | None) -> dict[str, Any]:
    values = {v: level.get(v) for v in ("t", "q", "u", "v")}
    speed, direction = level.get("speed"), level.get("direction")
    if (
        speed is not None
        and speed >= 0
        and (speed == 0 or direction is not None and 0 <= direction <= 360)
    ):
        angle = np.deg2rad(direction or 0)
        values.update(u=-speed * np.sin(angle), v=-speed * np.cos(angle))
    if values["q"] is None:
        ratio, td, t, rh = (level.get(k) for k in ("r", "td", "t", "rh"))
        if ratio is not None and ratio >= 0:
            values["q"] = ratio / (1 + ratio)
        elif pressure is not None:
            vapor = None
            if td is not None and 150 <= td <= 350 and (t is None or td <= t + 0.5):
                vapor = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65))
            elif (
                td is None
                and t is not None
                and 150 <= t <= 350
                and rh is not None
                and 0 <= rh <= 100
            ):
                vapor = rh / 100 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
            if vapor is not None and 0 <= vapor < pressure:
                values["q"] = 0.622 * vapor / (pressure - 0.378 * vapor)
    return values
