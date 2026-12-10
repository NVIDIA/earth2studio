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

"""Template-qualified WIS2 BUFR observations in NNJA conventional wide layout.

Decode through earth2bufr only. Values use SI units and naive UTC timestamps.
Quality 2 means unchecked, not assimilation quality control. Unsupported messages
and malformed subsets are warned about and skipped; a file without BUFR raises.
There is no download, deduplication, temporal filtering, or source-specific state.
"""

from __future__ import annotations

import math
import tempfile
import warnings
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pandas as pd
import pyarrow as pa

from earth2studio.data.utils_bufr import (
    BUFR_DEPENDENCY_KEY,
    default_decode_threads,
    earth2bufr,
)
from earth2studio.utils.imports import check_optional_dependencies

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
_LAND = {307080, 307090, 307091, 307092, 307096}
_SEA = {308009, 315008, 315009}
_TEMP = {309052, 309056, 309057}


@check_optional_dependencies(BUFR_DEPENDENCY_KEY)
def decode_wis2(path: str) -> list[dict[str, Any]]:
    """Decode qualified conventional BUFR messages into mass/wind row dictionaries.

    Qualified templates: SYNOP 307080/090/091/092/096 (181/281), marine
    308009 and 315008/009 (180/280), TEMP 309052/056/057 (120/220), AMDAR
    311001 (131/231), and 321022 wind-profiler levels with equipment code 6
    (223). Aircraft pressure is used only when measured: generic height is
    not pressure altitude. No report type is inferred from a filename or topic.

    Missing observations/qualities are omitted; missing metadata is ``None``.
    Message decode failures and unsupported templates emit ``RuntimeWarning``;
    usable messages in the same file are retained. File/metadata errors propagate.
    Templates using string-width operators (notably 307092 and 315009) require
    earth2bufr support for those operators; older decoders warn and skip them.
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
                templates = {int(d.replace("-", "")) for d in message.descriptors}
                _classification(templates)
                # Isolate messages so unrelated templates cannot share a schema.
                with tempfile.NamedTemporaryFile(suffix=".bufr") as selected:
                    stream.seek(message.offset)
                    selected.write(stream.read(message.size_bytes))
                    selected.flush()
                    # WIS2 producers use NUL-padded IA5 station identifiers.
                    with earth2bufr.open_bufr(selected.name, strict=False) as bufr:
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
                                    rows.extend(_subset(templates, entries))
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
    matches: list[tuple[str, tuple[int | None, int], str]] = []
    if templates & _LAND:
        matches.append(("ADPSFC", (181, 281), "surface"))
    if templates & _SEA:
        matches.append(("SFCSHP", (180, 280), "surface"))
    if templates & _TEMP:
        matches.append(("ADPUPA", (120, 220), "sounding"))
    if 311001 in templates:
        matches.append(("AIRCFT", (131, 231), "aircraft"))
    if 321022 in templates:
        matches.append(("PROFLR", (None, 223), "profiler"))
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
        # A present but invalid dewpoint must not silently turn into an RH report.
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


def _subset(
    templates: set[int], entries: list[tuple[int, Any]]
) -> list[dict[str, Any]]:
    """Separate header/levels and emit independently typed mass and wind rows."""
    family, types, kind = _classification(templates)
    header: dict[str, Any] = {}
    levels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    pending: dict[str, Any] = {}
    sensor_height = sea_height = None
    for code, value in entries:
        if kind == "surface":
            # Standard pressure/geopotential pairs are not station observations.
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
        if kind == "sounding" and code in (4086, 8042):
            pending[_FIELDS[code]] = value
            continue
        if (kind == "sounding" and code == 7004) or (
            kind == "profiler" and code == 7007
        ):
            current = dict(pending)
            pending.clear()
            current["pres" if kind == "sounding" else "elev"] = value
            levels.append(current)
            continue
        name = _FIELDS.get(code)
        if name is None:
            continue
        target = current if current is not None else header
        if name in target:
            if kind == "surface":
                # Ordinary observations precede statistics/extra averaging periods.
                continue
            raise ValueError(f"Ambiguous repeated {name} in {kind} group")
        target[name] = value
    if kind in ("surface", "aircraft"):
        levels = [header.copy()]
    if kind == "profiler" and header.get("equipment") != 6:
        raise ValueError("Only wind profilers with equipment code 6 are qualified")
    if not any(
        level.get(k) is not None
        for level in levels
        for k in ("t", "td", "q", "r", "rh", "speed", "u", "v", "pres")
    ):
        return []  # NIL subset
    parts: list[Any] = [
        header.get(k) for k in ("year", "month", "day", "hour", "minute")
    ]
    if any(v is None for v in parts):
        raise ValueError("Missing decoded report time")
    report_time = pd.Timestamp(
        datetime(
            int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        )
    ) + pd.Timedelta(seconds=_valid(header.get("second"), 0, 60) or 0)
    report_lat = _valid(header.get("lat"), -90, 90)
    report_lon = _valid(header.get("lon"), -180, 360)
    station_elev = _valid(header.get("station_elev"), -500, 9000)
    rows = []
    for level in levels:
        lat = _valid(level.get("lat", report_lat), -90, 90)
        lon = _valid(level.get("lon", report_lon), -180, 360)
        if lat is None or lon is None:
            continue
        dlat = _valid(level.get("dlat", 0) or 0, -180, 180)
        dlon = _valid(level.get("dlon", 0) or 0, -360, 360)
        if dlat is None or dlon is None or not -90 <= lat + dlat <= 90:
            continue
        pressure = _valid(level.get("pres"), 30000 if kind == "surface" else 1, 120000)
        height = _valid(level.get("elev"), -500, 60000)
        if kind == "surface":
            height = station_elev
        elif kind == "aircraft":
            height = _valid(level.get("geometric_altitude"), -500, 32000)
        significance = int(_valid(level.get("significance"), 0, (1 << 18) - 2) or 0)
        surface = kind == "surface" or (
            kind == "sounding" and bool(significance & (1 << 17))
        )
        cat = 0 if surface else (1 if significance & (1 << 16) else None)
        values = _values(level, pressure)
        if surface and pressure is not None and pressure >= 50000:
            values["pres"] = pressure
        dt = _valid(level.get("dt", 0) or 0, -86400, 86400)
        if dt is None:
            continue
        common = dict(
            time=report_time + pd.Timedelta(seconds=dt),
            report_time=report_time,
            cycle_time=(report_time - pd.Timedelta(hours=3)).ceil("6h"),
            pres=pressure,
            elev=height,
            level_cat=cat,
            lat=lat + dlat,
            lon=(lon + dlon) % 360,
            report_lat=report_lat,
            report_lon=report_lon % 360 if report_lon is not None else None,
            station=_station(header),
            station_elev=station_elev,
            pressure_quality=2 if pressure is not None else None,
            radius_curvature=None,
            geoid_undulation=None,
        )
        common["class"] = family
        for typ, variables in zip(types, (("t", "q", "pres"), ("u", "v"))):
            if typ is None:
                continue
            row = dict(common, type=typ)
            if kind == "surface" and "u" in variables:
                if header.get("wind_sea_height") is not None and family == "SFCSHP":
                    row["elev"] = header["wind_sea_height"]
                elif station_elev is not None:
                    wind_height = header.get("wind_height")
                    row["elev"] = station_elev + (
                        10 if wind_height is None else wind_height
                    )
            for variable in variables:
                if values.get(variable) is not None:
                    row[f"observation_{variable}"] = values[variable]
                    row[f"quality_{variable}"] = 2
            if any(f"observation_{variable}" in row for variable in variables):
                rows.append(row)
    return rows
