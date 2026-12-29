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

"""Global weather observations published through the WMO WIS2 network."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import ipaddress
import json
import math
import re
import shutil
import tempfile
import uuid
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import aiohttp
import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger
from yarl import URL

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    atomic_write_bytes,
    datasource_cache_dir,
    prep_data_inputs,
)
from earth2studio.data.utils_bufr import default_decode_threads
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    _conv_stream_schema,
    _validate_layout,
    assemble_frame,
    resolve_output_schema,
)
from earth2studio.lexicon.wis2 import WIS2ObsConvLexicon
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.time import normalize_time_tolerance
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray

try:
    import earth2bufr
except ImportError:
    OptionalDependencyFailure("data")
    earth2bufr = None  # type: ignore[assignment]

# WMO Table B semantics, independent of decoder display names. In particular,
# 010051 (MSLP) is deliberately absent: it is never station/level pressure.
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
    7002: "geometric_altitude",
    7030: "station_elev",
    7031: "barometer_elev",
    7001: "station_elev",
    1001: "block",
    1002: "number",
    1005: "station",
    1011: "station",
    1008: "station",
    1006: "flight_number",
    1087: "station",
    1125: "wigos_series",
    1126: "wigos_issuer",
    1127: "wigos_issue",
    1128: "wigos_local",
    2003: "equipment",
}
_MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
_MAX_INDEX_BYTES = 16 * 1024 * 1024
_INDEX_PAGE_SIZE = 500
_INDEX_TIMEOUT = 120
_MAX_INDEX_PAGES = 10000
# Recursive Table D expansions and Table B packing match WMO v44 from these
# versions onward (ecCodes WMO tables 13--44). Older/newer tables are unqualified.
_TABLE_MIN_VERSION = {
    301150: 28,
    307080: 14,
    307090: 14,
    307091: 16,
    307096: 14,
    308009: 13,
    315008: 22,
    309052: 13,
    309056: 31,
    309057: 31,
    311001: 13,
    321022: 13,
    301032: 13,
    321021: 13,
    25020: 13,
    25021: 13,
    8021: 13,
    4025: 13,
    101000: 13,
    31001: 13,
}


def _public_address(host: str) -> None:
    """Reject non-public IP literals, including IPv4 mapped into IPv6."""
    address = ipaddress.ip_address(host)
    address = getattr(address, "ipv4_mapped", None) or address
    if not address.is_global or address.is_multicast:
        raise ValueError(f"Non-public WIS2 destination: {host}")


class _PublicResolver(aiohttp.resolver.ThreadedResolver):
    """Validate the actual DNS answers used by the HTTP connector."""

    async def resolve(self, *args: Any, **kwargs: Any) -> Any:
        addresses = await super().resolve(*args, **kwargs)
        for address in addresses:
            _public_address(address["host"])
        return addresses


async def _check_destination(
    session: aiohttp.ClientSession, context: Any, params: Any
) -> None:
    """Check URL literals on initial requests and redirects (which bypass DNS)."""
    url = params.url
    if hasattr(params, "response"):
        location = params.response.headers.get(
            "Location"
        ) or params.response.headers.get("URI")
        if location:
            url = url.join(URL(location))
    if url.scheme not in ("http", "https") or not url.host or url.user is not None:
        raise ValueError(f"Unsupported WIS2 URL: {url}")
    try:
        ipaddress.ip_address(url.host)
    except ValueError:
        if re.fullmatch(
            r"(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*\.?", url.host, re.I
        ):
            raise ValueError(f"Non-public or ambiguous WIS2 destination: {url.host}")
        return
    _public_address(url.host)


def _http_session(timeout: float) -> aiohttp.ClientSession:
    """Use a public-only connector for both index and producer requests."""
    trace = aiohttp.TraceConfig()
    trace.on_request_start.append(_check_destination)
    trace.on_request_redirect.append(_check_destination)
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(resolver=_PublicResolver()),
        trace_configs=[trace],
        auto_decompress=False,
        headers={"Accept-Encoding": "identity"},
        timeout=aiohttp.ClientTimeout(total=timeout, connect=10),
    )


def _expand_payload(data: bytes, compressed: bool = False) -> bytes:
    """Bound both encoded and expanded payloads before writing the BUFR cache."""
    if len(data) > _MAX_PAYLOAD_BYTES:
        raise ValueError("WIS2 payload exceeds byte limit")
    if compressed or data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(_MAX_PAYLOAD_BYTES + 1)
        if len(data) > _MAX_PAYLOAD_BYTES:
            raise ValueError("Expanded WIS2 payload exceeds byte limit")
    return data


async def _read_bounded(response: Any, limit: int) -> bytes:
    """Read a response incrementally, failing before an oversized body is parsed."""
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("Unexpected WIS2 HTTP Content-Encoding")
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        if len(data) + len(chunk) > limit:
            raise ValueError("WIS2 response exceeds byte limit")
        data.extend(chunk)
    return bytes(data)


def _verify_integrity(data: bytes, notice: dict[str, Any]) -> None:
    """Verify the WNM base64 digest of the published file, when supplied."""
    integrity = notice["properties"].get("integrity")
    if integrity is None:
        return
    method = integrity["method"]
    if method not in ("sha256", "sha384", "sha512", "sha3-256", "sha3-384", "sha3-512"):
        raise ValueError(f"Unsupported WIS2 integrity method: {method}")
    expected = base64.b64decode(integrity["value"], validate=True)
    if hashlib.new(method.replace("-", "_"), data).digest() != expected:
        raise ValueError("WIS2 payload integrity mismatch")


@check_optional_dependencies()
def decode_wis2(path: str, templates: set[int] | None = None) -> list[dict[str, Any]]:
    """Decode BUFR into NNJA mass/wind rows in SI units and naive UTC.

    Optional template selection skips unrelated messages before decoding.
    Unsupported messages and malformed subsets warn and skip; file errors raise.
    Quality 2 denotes unchecked data. Operator support depends on earth2bufr.
    """
    default_decode_threads()
    messages = earth2bufr.get_metadata(path).messages
    if not messages:
        raise ValueError(f"No BUFR messages in {path}")
    rows: list[dict[str, Any]] = []
    with open(path, "rb") as stream:
        for message in messages:
            context = f"{path}, message {message.source_message_index}"
            try:
                descriptors = {int(d.replace("-", "")) for d in message.descriptors}
                if templates is not None and not descriptors & templates:
                    continue
                _classification(descriptors)
                version = message.master_table_version
                if any(
                    d not in _TABLE_MIN_VERSION
                    or not _TABLE_MIN_VERSION[d] <= version <= 44
                    for d in descriptors
                ):
                    raise ValueError(
                        f"Unqualified BUFR master table version {version} for {sorted(descriptors)}"
                    )
                with tempfile.TemporaryDirectory() as directory:
                    selected = Path(directory) / "message.bufr"
                    stream.seek(message.offset)
                    selected.write_bytes(stream.read(message.size_bytes))
                    with earth2bufr.open_bufr(selected, strict=False) as bufr:
                        for batch in bufr.iter_batches(fixed_replication="structural"):
                            for subset in range(batch.num_rows):
                                try:
                                    entries = [
                                        entry
                                        for index, field in enumerate(batch.schema)
                                        for entry in _entries(
                                            field.name, batch.column(index)[subset]
                                        )
                                    ]
                                    rows.extend(_subset(descriptors, entries))
                                except (ValueError, TypeError, OverflowError) as exc:
                                    warnings.warn(
                                        f"{context}, subset {subset}: {exc}",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
            except (ValueError, TypeError, OverflowError) as exc:
                warnings.warn(f"{context}: {exc}", RuntimeWarning, stacklevel=2)
    return rows


def _entries(name: str, scalar: pa.Scalar) -> Iterator[tuple[int, Any]]:
    """Walk structural Arrow replications in descriptor order, retaining levels."""
    if pa.types.is_struct(scalar.type):
        if scalar.is_valid:
            for index, field in enumerate(scalar.type):
                yield from _entries(field.name, scalar[index])
    elif (
        pa.types.is_list(scalar.type)
        or pa.types.is_large_list(scalar.type)
        or pa.types.is_fixed_size_list(scalar.type)
    ):
        if scalar.is_valid:
            for child in scalar.values:
                yield from _entries(name, child)
    elif name.startswith("B") and name[1:7].isdigit():
        code = int(name[1:7])
        if code in _FIELDS or code in (7007, 7032, 7033):
            value = scalar.as_py()
            if isinstance(value, str):
                value = value.strip("\x00 \t\r\n") or None
            yield code, value


def _classification(templates: set[int]) -> tuple[str, tuple[int | None, int], str]:
    """Assign only report families whose template semantics are qualified here."""
    matches = [
        (family, types, kind)
        for codes, family, types, kind in (
            WIS2Synop._REPORT,
            WIS2Marine._REPORT,
            WIS2Temp._REPORT,
            ({311001}, "AIRCFT", (131, 231), "aircraft"),
            ({321022}, "PROFLR", (None, 223), "profiler"),
        )
        if templates & codes
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Unsupported or ambiguous BUFR templates: {sorted(templates)}"
        )
    return matches[0]


def _valid(value: Any, lower: float, upper: float) -> float | None:
    """Return finite numeric data within inclusive physical limits."""
    if (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and lower <= value <= upper
    ):
        return float(value)
    return None


def _values(level: dict[str, Any], pressure: float | None) -> dict[str, float | None]:
    """Validate SI observations; derive wind and NCEP Tetens specific humidity."""
    values = {
        "t": _valid(level.get("t"), 150, 350),
        "q": _valid(level.get("q"), 0, 0.1),
        "u": _valid(level.get("u"), -200, 200),
        "v": _valid(level.get("v"), -200, 200),
    }
    speed = _valid(level.get("speed"), 0, 200)
    direction = _valid(level.get("direction"), 0, 360)
    if speed is not None and (speed == 0 or direction is not None):
        angle = math.radians(direction or 0)
        values.update(u=-speed * math.sin(angle), v=-speed * math.cos(angle))
    if values["q"] is not None:
        return values
    ratio = _valid(level.get("r"), 0, 1 / 9)
    if ratio is not None:
        values["q"] = ratio / (1 + ratio)
        return values
    if pressure is None:
        return values
    td, t = _valid(level.get("td"), 150, 350), values["t"]
    vapor = None
    if td is not None and (t is None or td <= t + 0.5):
        vapor = 610.78 * math.exp(17.269 * (td - 273.16) / (td - 35.86))
    elif level.get("td") is None and t is not None:
        rh = _valid(level.get("rh"), 0, 100)
        if rh is not None:
            vapor = rh / 100 * 610.78 * math.exp(17.269 * (t - 273.16) / (t - 35.86))
    if vapor is not None and 0 <= vapor < pressure:
        values["q"] = _valid(0.622 * vapor / (pressure - 0.378 * vapor), 0, 0.1)
    return values


def _station(header: dict[str, Any]) -> str | None:
    """Prefer native platform/WMO identifiers, with a complete WIGOS fallback."""
    station = header.get("station") or header.get("flight_number")
    if station is not None:
        return str(int(station)) if isinstance(station, float) else str(station)
    block = _valid(header.get("block"), 0, 99)
    number = _valid(header.get("number"), 0, 999)
    if block is not None and number is not None:
        return f"{int(block):02d}{int(number):03d}"
    wigos: list[Any] = [
        header.get(f"wigos_{k}") for k in ("series", "issuer", "issue", "local")
    ]
    if all(v is not None for v in wigos):
        return "-".join([*(str(int(v)) for v in wigos[:3]), str(wigos[3])])
    return None


def _report_levels(
    entries: list[tuple[int, Any]], kind: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Group ordered descriptors into a report header and observation levels."""
    header: dict[str, Any] = {}
    levels: list[dict[str, Any]] = []
    target = header
    pending: dict[str, Any] = {}
    level_start = {"sounding": 7004, "profiler": 7007}.get(kind)
    sensor_height = sea_height = None
    for code, value in entries:
        if kind == "surface":
            if code in (7004, 10009, 7009):
                continue
            if code in (7032, 7033):
                if code == 7032:
                    sensor_height = _valid(value, 0, 500)
                else:
                    sea_height = _valid(value, -500, 1000)
                continue
            if code in (11001, 11002, 11003, 11004) and "wind_height" not in header:
                header["wind_height"] = sensor_height
                header["wind_sea_height"] = sea_height
            name = _FIELDS.get(code)
            if name in ("t", "td", "q", "r", "rh", "pres") and name not in header:
                header[f"{name}_sea_height"] = sea_height
                header[f"{name}_height"] = sensor_height
        if kind == "sounding" and code in (4086, 8042):
            pending[_FIELDS[code]] = value
            continue
        if code == level_start:
            target, pending = pending, {}
            target["pres" if kind == "sounding" else "elev"] = value
            levels.append(target)
            continue
        name = _FIELDS.get(code)
        if name is None:
            continue
        if name in target:
            if kind == "surface":
                continue
            raise ValueError(f"Ambiguous repeated {name} in {kind} group")
        target[name] = value
    if kind in ("surface", "aircraft"):
        levels = [header]
    if kind == "profiler" and header.get("equipment") != 6:
        raise ValueError("Only wind profilers with equipment code 6 are qualified")
    return header, levels


def _level_coords(
    level: dict[str, Any], report: dict[str, Any], kind: str
) -> dict[str, Any] | None:
    """Resolve one level's pressure, height, time and position relative to its report."""
    lat = _valid(level.get("lat", report["report_lat"]), -90, 90)
    lon = _valid(level.get("lon", report["report_lon"]), -180, 360)
    dlat = _valid(level.get("dlat") or 0, -180, 180)
    dlon = _valid(level.get("dlon") or 0, -360, 360)
    dt = _valid(level.get("dt") or 0, -86400, 86400)
    if lat is None or lon is None or dlat is None or dlon is None or dt is None:
        return None
    if not -90 <= lat + dlat <= 90:
        return None

    pressure = _valid(level.get("pres"), 30000 if kind == "surface" else 1, 120000)
    height = _valid(level.get("elev"), -500, 60000)
    if kind == "surface":
        height = report["station_elev"]
    elif kind == "aircraft":
        height = _valid(level.get("geometric_altitude"), -500, 32000)
    significance = int(_valid(level.get("significance"), 0, (1 << 18) - 2) or 0)
    surface = kind == "surface" or (
        kind == "sounding" and bool(significance & (1 << 17))
    )
    return dict(
        time=report["report_time"] + pd.Timedelta(seconds=dt),
        pres=pressure,
        pressure_quality=2 if pressure is not None else None,
        elev=height,
        level_cat=0 if surface else (1 if significance & (1 << 16) else None),
        lat=lat + dlat,
        lon=(lon + dlon) % 360,
    )


def _subset(
    templates: set[int], entries: list[tuple[int, Any]]
) -> list[dict[str, Any]]:
    """Normalize a report, then emit separate NNJA mass/wind rows for each level."""
    family, types, kind = _classification(templates)
    header, levels = _report_levels(entries, kind)
    if not any(
        level.get(k) is not None
        for level in levels
        for k in ("t", "td", "q", "r", "rh", "speed", "u", "v", "pres")
    ):
        return []
    if any(header.get(k) is None for k in ("year", "month", "day", "hour", "minute")):
        raise ValueError("Missing decoded report time")
    report_time = pd.Timestamp(
        datetime(
            year=int(header["year"]),
            month=int(header["month"]),
            day=int(header["day"]),
            hour=int(header["hour"]),
            minute=int(header["minute"]),
        )
    ) + pd.Timedelta(seconds=_valid(header.get("second"), 0, 60) or 0)
    report_lon = _valid(header.get("lon"), -180, 360)
    station_elev = _valid(header.get("station_elev"), -500, 9000)
    report = dict(
        report_time=report_time,
        cycle_time=(report_time - pd.Timedelta(hours=3)).ceil("6h"),
        report_lat=_valid(header.get("lat"), -90, 90),
        report_lon=report_lon % 360 if report_lon is not None else None,
        station=_station(header),
        station_elev=station_elev,
        radius_curvature=None,
        geoid_undulation=None,
    )
    report["class"] = family
    wind_elev = header.get("wind_sea_height") if family == "SFCSHP" else None
    if wind_elev is None and station_elev is not None:
        sensor_height = header.get("wind_height")
        wind_elev = station_elev + (10 if sensor_height is None else sensor_height)

    rows = []
    for level in levels:
        coords = _level_coords(level, report, kind)
        if coords is None:
            continue
        pressure = coords["pres"]
        values = _values(level, pressure)
        if coords["level_cat"] == 0 and pressure is not None and pressure >= 50000:
            values["pres"] = pressure
        for typ, variables in zip(types, (("t", "q", "pres"), ("u", "v"))):
            present = {v: values[v] for v in variables if values.get(v) is not None}
            if typ is None or not present:
                continue
            heights: dict[float | None, dict[str, float | None]] = {}
            for v, value in present.items():
                height = coords["elev"]
                if kind == "surface" and v in ("u", "v"):
                    height = wind_elev
                elif kind == "surface":
                    sensor = v
                    if v == "q":
                        sensor = next(
                            (
                                k
                                for k in ("q", "r", "td", "rh")
                                if level.get(k) is not None
                            ),
                            "q",
                        )
                    if family == "SFCSHP":
                        height = level.get(f"{sensor}_sea_height", height)
                    elif v != "pres" and station_elev is not None:
                        sensor_height = level.get(f"{sensor}_height")
                        if sensor_height is not None:
                            height = station_elev + sensor_height
                    if v == "pres" and header.get("barometer_elev") is not None:
                        height = _valid(header["barometer_elev"], -500, 9000)
                    if height is None:
                        height = coords["elev"]
                heights.setdefault(height, {})[v] = value
            for height, observations in heights.items():
                row = dict(report, **coords, type=typ)
                row["elev"] = height
                row.update(
                    {f"observation_{v}": value for v, value in observations.items()}
                )
                row.update({f"quality_{v}": 2 for v in observations})
                if (
                    kind == "surface"
                    and "pres" in present
                    and "pres" not in observations
                ):
                    row["pressure_quality"] = None
                rows.append(row)
    return rows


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
    identity["cache_version"] = 2
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _conventional(notice: dict[str, Any]) -> bool:
    props = notice["properties"]
    topic = props.get("topic", "")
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


@check_optional_dependencies()
class _WIS2Base(ABC):
    """Shared WIS2 notification discovery, payload transport and frame assembly."""

    SOURCE_ID: str
    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA
    LEXICON = WIS2ObsConvLexicon
    lexicon = WIS2ObsConvLexicon
    BASE_URL = (
        "https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages/items"
    )

    @classmethod
    @abstractmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select candidate notifications before downloading their payloads."""

    @classmethod
    @abstractmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Decode the report families supported by this concrete source."""

    def __init__(
        self,
        time_tolerance: TimeTolerance = (
            np.timedelta64(-30, "m"),
            np.timedelta64(0, "m"),
        ),
        layout: Literal["wide", "long"] = "wide",
        topic: str = "origin/a/wis2",
        cache: bool = True,
        verbose: bool = True,
        async_workers: int = 16,
        async_timeout: float = 600,
        retries: int = 3,
        errors: Literal["warn", "raise"] = "warn",
        search_tolerance: TimeTolerance = (
            np.timedelta64(-30, "m"),
            np.timedelta64(0, "m"),
        ),
    ) -> None:
        self.time_tolerance = _bounds(time_tolerance)
        self.search_tolerance = _bounds(search_tolerance)
        self._layout = _validate_layout(layout)
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("topic must be a nonempty prefix")
        if errors not in ("warn", "raise"):
            raise ValueError("errors must be 'warn' or 'raise'")
        if type(async_workers) is not int or async_workers < 1:
            raise ValueError("async_workers must be a positive integer")
        if type(retries) is not int or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        if not np.isfinite(async_timeout) or async_timeout <= 0:
            raise ValueError("async_timeout must be finite and positive")
        self.topic, self.errors, self.verbose = topic, errors, verbose
        self.max_concurrent_downloads = async_workers
        self.async_timeout, self.retries = async_timeout, retries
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
        cutoff = _utc(pd.Timestamp.now(tz="UTC"))
        windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for t in times:
            lower = t + self.search_tolerance[0]
            upper = min(cutoff, t + self.search_tolerance[1])
            if lower > upper:
                continue
            if windows and lower <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(upper, windows[-1][1]))
            else:
                windows.append((lower, upper))
        pieces: list[tuple[None, pa.Table]] = []
        async with _http_session(_INDEX_TIMEOUT) as client:
            notices = {}
            for lower, upper in windows:
                for notice in await self._records(client, lower, upper):
                    notices[_notice_key(notice)] = notice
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
                stamp = _utc(props["pubtime"])
                for t in times:
                    if (
                        t + self.search_tolerance[0]
                        <= stamp
                        <= min(cutoff, t + self.search_tolerance[1])
                    ):
                        latest[t, key] = notice
            eligible: dict[str, set[pd.Timestamp]] = {}
            for (t, _), notice in latest.items():
                eligible.setdefault(_notice_key(notice), set()).add(t)
            records = [notices[key] for key in eligible]
            decoded_tasks: dict[str, asyncio.Task[list[dict[str, Any]]]] = {}
            seen: dict[str, set[int]] = {}

            async def load(notice: dict[str, Any]) -> tuple[str, pa.Table] | None:
                try:
                    path = await self._payload(client, notice)

                    def fingerprint() -> str:
                        with open(path, "rb") as stream:
                            return hashlib.file_digest(stream, "sha256").hexdigest()

                    digest = await asyncio.to_thread(fingerprint)
                    if digest not in decoded_tasks:
                        decoded_tasks[digest] = asyncio.create_task(
                            asyncio.to_thread(self._decode, str(path))
                        )
                    decoded = await decoded_tasks[digest]
                    selected = seen.setdefault(digest, set())
                    indices = {
                        index
                        for index, row in enumerate(decoded)
                        if index not in selected
                        and any(
                            t + self.time_tolerance[0]
                            <= _utc(row["report_time"])
                            <= t + self.time_tolerance[1]
                            for t in eligible[_notice_key(notice)]
                        )
                    }
                    selected.update(indices)
                    rows = [
                        row
                        for index, row in enumerate(decoded)
                        if index in indices
                        and any(
                            row.get(f"observation_{v}") is not None for v in variables
                        )
                    ]
                    table = pa.Table.from_pylist(rows, schema=wide)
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
                decoded_tasks.clear()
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
            query_start = start.floor("s")
            query_end = end.floor("s") + pd.Timedelta(seconds=1)
            params: dict[str, Any] | None = {
                "f": "json",
                "limit": _INDEX_PAGE_SIZE,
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
                if calls > _MAX_INDEX_PAGES:
                    raise RuntimeError(
                        "WIS2 index exceeded pagination limit; result is incomplete"
                    )

                async def request() -> dict[str, Any]:
                    async with client.get(url, params=params) as response:
                        response.raise_for_status()
                        return json.loads(
                            await _read_bounded(response, _MAX_INDEX_BYTES)
                        )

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
                    ordered = stamp.floor("ms") >= previous.floor("ms")
                    if not query_start <= stamp < query_end or not ordered:
                        raise RuntimeError(
                            "WIS2 index did not honor publication bounds/order"
                        )
                    previous = stamp
                    if start <= stamp <= end and self._accept_notice(notice):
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
                    if expected is None and len(features) >= _INDEX_PAGE_SIZE:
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
    ) -> Path:
        directory = Path(self.cache)
        directory.mkdir(parents=True, exist_ok=True)
        key = _notice_key(notice)
        path = directory / (key + ".bufr")
        if path.is_file():
            if path.stat().st_size > _MAX_PAYLOAD_BYTES:
                raise ValueError("Cached WIS2 payload exceeds byte limit")
            return path
        content = notice["properties"].get("content") or {}
        encoding = content.get("encoding", "").lower()
        if encoding in ("base64", "gzip", "base64+gzip", "gzip+base64"):
            if len(content["value"]) > 4 * ((_MAX_PAYLOAD_BYTES + 2) // 3):
                raise ValueError("Embedded WIS2 payload exceeds byte limit")
            data = base64.b64decode(content["value"], validate=True)
            if encoding != "base64":
                data = _expand_payload(data, compressed=True)
            _verify_integrity(data, notice)
            data = _expand_payload(data)
            atomic_write_bytes(path, data)
            return path
        links = [
            link
            for link in notice.get("links", [])
            if link.get("rel") in ("canonical", "update") and link.get("href")
        ]
        if not links:
            raise ValueError("No embedded payload or canonical/update link")
        links.sort(key=lambda link: link["rel"] != "update")
        failure: Exception | None = None
        for link in links:
            try:
                url = link["href"]
                parsed = urlsplit(url)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    raise ValueError(f"Unsupported WIS2 payload URL: {url}")

                async def request() -> bytes:
                    async with client.get(url) as response:
                        response.raise_for_status()
                        return await _read_bounded(response, _MAX_PAYLOAD_BYTES)

                data = await async_retry(
                    request,
                    retries=self.retries,
                    exceptions=(aiohttp.ClientError, TimeoutError),
                )
                _verify_integrity(data, notice)
                atomic_write_bytes(path, _expand_payload(data))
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
        """Check for family notifications within 30 minutes of UTC publication time.

        This probes candidate notifications, not decoded data; index errors raise.
        """
        stamp = _utc(time)

        async def probe() -> bool:
            """Query the replay index within the bounded publication interval."""
            source = cls(verbose=False)
            async with _http_session(_INDEX_TIMEOUT) as client:
                return bool(
                    await source._records(
                        client,
                        stamp - pd.Timedelta(minutes=30),
                        stamp + pd.Timedelta(minutes=30),
                    )
                )

        return _sync_async(probe)


def _matches_notice(
    notice: dict[str, Any], topics: tuple[str, ...], headings: tuple[str, ...]
) -> bool:
    """Match native topic segments or GTS bulletin headings without decoding."""
    props = notice["properties"]
    segments = props.get("topic", "").lower().split("/")
    heading = props.get("gts", {}).get("ttaaii", "")
    return any(topic in segments for topic in topics) or heading.startswith(headings)


class WIS2Synop(_WIS2Base):
    """Global land surface observations published through WMO WIS2.

    Retrieves SYNOP station reports of wind, temperature, humidity and pressure
    from publishers worldwide. Discovery uses the WIS2 Global Replay service
    hosted by Environment and Climate Change Canada.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Observation-time offsets from the requested time, default (-30 minutes, 0).
        A timedelta gives symmetric bounds; a pair gives (lower, upper) offsets.
    layout : {"wide", "long"}, optional
        Output layout, default "wide", with observation/quality columns per variable.
    topic : str, optional
        Topic prefix: "origin/a/wis2" (default) searches all publishers;
        "origin/a/wis2/uk-metoffice" or "origin/a/wis2/ma-marocmeteo" selects one
        publisher, not a region. Published category paths can narrow it further.
        Discover prefixes in notification properties at
        https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages/items.
    cache : bool, optional
        Retain downloaded payloads, default True.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum simultaneous payload requests, default 16.
    async_timeout : float, optional
        Fetch deadline in seconds, default 600; in-flight work drains on exit.
    retries : int, optional
        Request retries, default 3.
    errors : {"warn", "raise"}, optional
        Payload failure handling, default "warn". Index errors always propagate.
    search_tolerance : TimeTolerance, optional
        Independent publication-time offsets, default (-30 minutes, 0), without
        extra padding. Accepts a timedelta or pair, e.g. (timedelta(hours=-1),
        timedelta(minutes=15)); future bounds are capped at now. Widen this window
        to include late publications without widening the observation window.

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu
    """

    SOURCE_ID = "earth2studio.data.WIS2Synop"
    _REPORT = (
        {307080, 307090, 307091, 307096},
        "ADPSFC",
        (181, 281),
        "surface",
    )

    @classmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select land SYNOP notifications."""
        return _matches_notice(notice, ("synop",), ("IS",))

    @classmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Decode land SYNOP messages only."""
        return decode_wis2(path, templates=cls._REPORT[0])


class WIS2Marine(_WIS2Base):
    """Global ship and buoy weather observations published through WMO WIS2.

    Retrieves marine reports of wind, temperature, humidity and pressure from
    publishers worldwide. Discovery uses the WIS2 Global Replay service hosted
    by Environment and Climate Change Canada.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Observation-time offsets from the requested time, default (-30 minutes, 0).
        A timedelta gives symmetric bounds; a pair gives (lower, upper) offsets.
    layout : {"wide", "long"}, optional
        Output layout, default "wide", with observation/quality columns per variable.
    topic : str, optional
        Topic prefix: "origin/a/wis2" (default) searches all publishers;
        "origin/a/wis2/uk-metoffice" or "origin/a/wis2/ma-marocmeteo" selects one
        publisher, not a region. Published category paths can narrow it further.
        Discover prefixes in notification properties at
        https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages/items.
    cache : bool, optional
        Retain downloaded payloads, default True.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum simultaneous payload requests, default 16.
    async_timeout : float, optional
        Fetch deadline in seconds, default 600; in-flight work drains on exit.
    retries : int, optional
        Request retries, default 3.
    errors : {"warn", "raise"}, optional
        Payload failure handling, default "warn". Index errors always propagate.
    search_tolerance : TimeTolerance, optional
        Independent publication-time offsets, default (-30 minutes, 0), without
        extra padding. Accepts a timedelta or pair, e.g. (timedelta(hours=-1),
        timedelta(minutes=15)); future bounds are capped at now. Widen this window
        to include late publications without widening the observation window.

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu
    """

    SOURCE_ID = "earth2studio.data.WIS2Marine"
    _REPORT = ({308009, 315008}, "SFCSHP", (180, 280), "surface")

    @classmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select marine notifications."""
        return _matches_notice(notice, ("marine", "ship", "buoy"), ("IO",))

    @classmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Decode marine messages only."""
        return decode_wis2(path, templates=cls._REPORT[0])


class WIS2Temp(_WIS2Base):
    """Global radiosonde upper-air observations published through WMO WIS2.

    TEMP is the meteorological report category for balloon soundings containing
    vertical profiles of temperature, humidity and wind at measured pressures.
    Retrieves reports from publishers worldwide through the WIS2 Global Replay
    service hosted by Environment and Climate Change Canada.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Report-time offsets from the requested time, default (-30 minutes, 0).
        A timedelta gives symmetric bounds; a pair gives (lower, upper) offsets.
        Selection uses the profile header time, retaining all its levels.
    layout : {"wide", "long"}, optional
        Output layout, default "wide", with observation/quality columns per variable.
    topic : str, optional
        Topic prefix: "origin/a/wis2" (default) searches all publishers;
        "origin/a/wis2/uk-metoffice" or "origin/a/wis2/ma-marocmeteo" selects one
        publisher, not a region. Published category paths can narrow it further.
        Discover prefixes in notification properties at
        https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages/items.
    cache : bool, optional
        Retain downloaded payloads, default True.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum simultaneous payload requests, default 16.
    async_timeout : float, optional
        Fetch deadline in seconds, default 600; in-flight work drains on exit.
    retries : int, optional
        Request retries, default 3.
    errors : {"warn", "raise"}, optional
        Payload failure handling, default "warn". Index errors always propagate.
    search_tolerance : TimeTolerance, optional
        Independent publication-time offsets, default (-30 minutes, 0), without
        extra padding. Accepts a timedelta or pair, e.g. (timedelta(hours=-1),
        timedelta(minutes=15)); future bounds are capped at now. Widen this window
        to include late publications without widening the observation window.

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu
    """

    SOURCE_ID = "earth2studio.data.WIS2Temp"
    _REPORT = ({309052, 309056, 309057}, "ADPUPA", (120, 220), "sounding")

    @classmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select candidate radiosonde notifications."""
        return _matches_notice(notice, ("temp", "radiosonde", "upper-air"), ("IU",))

    @classmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Decode TEMP profiles only."""
        return decode_wis2(path, templates=cls._REPORT[0])


class WIS2ObsConv(_WIS2Base):
    """Global conventional weather observations published through WMO WIS2.

    Combines land stations, ships, buoys, radiosondes, aircraft and wind profilers
    from publishers worldwide. Discovery uses the WIS2 Global Replay service
    hosted by Environment and Climate Change Canada. WIS2Synop, WIS2Marine and
    WIS2Temp select land surface, marine and radiosonde observations respectively.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Report-time offsets from the requested time, default (-30 minutes, 0).
        A timedelta gives symmetric bounds; a pair gives (lower, upper) offsets.
        Profiles are selected by header time, retaining all their levels.
    layout : {"wide", "long"}, optional
        Output layout, default "wide", with observation/quality columns per variable.
    topic : str, optional
        Topic prefix: "origin/a/wis2" (default) searches all publishers;
        "origin/a/wis2/uk-metoffice" or "origin/a/wis2/ma-marocmeteo" selects one
        publisher, not a region. Published category paths can narrow it further.
        Discover prefixes in notification properties at
        https://wis2-grep.weather.gc.ca/collections/wis2-notification-messages/items.
    cache : bool, optional
        Retain downloaded payloads, default True.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum simultaneous payload requests, default 16.
    async_timeout : float, optional
        Fetch deadline in seconds, default 600; in-flight work drains on exit.
    retries : int, optional
        Request retries, default 3.
    errors : {"warn", "raise"}, optional
        Payload failure handling, default "warn". Index errors always propagate.
    search_tolerance : TimeTolerance, optional
        Independent publication-time offsets, default (-30 minutes, 0), without
        extra padding. Accepts a timedelta or pair, e.g. (timedelta(hours=-1),
        timedelta(minutes=15)); future bounds are capped at now. Widen this window
        to include late publications without widening the observation window.

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu
    """

    SOURCE_ID = "earth2studio.data.WIS2ObsConv"

    @classmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select all supported conventional notification families."""
        return _conventional(notice)

    @classmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Decode the combined conventional stream."""
        return decode_wis2(path)
