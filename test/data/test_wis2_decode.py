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

import base64

import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import WIS2Marine, WIS2Synop, WIS2Temp
from earth2studio.data.wis2 import (
    _classification,
    _entries,
    _subset,
    _values,
    decode_wis2,
)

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
    assert len(rows) == 2
    mass, wind = rows
    assert (mass["type"], wind["type"]) == (181, 281)
    assert mass["report_time"] == pd.Timestamp("2026-12-09 18:00")
    assert 95000 < mass["pres"] < 103000
    assert 270 < mass["observation_t"] < 310
    assert 0 < mass["observation_q"] < 0.02
    assert abs(wind["observation_u"]) < 20
    assert abs(wind["observation_v"]) < 20


def test_surface_pressure_height_and_primary_observations():
    entries = _HEADER + [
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
    mass, wind = _subset({307080}, entries)
    assert (mass["type"], wind["type"]) == (181, 281)
    assert (mass["elev"], wind["elev"]) == (100, 118)
    assert mass["observation_pres"] == wind["pres"] == 99000
    assert wind["observation_u"] == pytest.approx(5)
    assert "observation_u" not in mass and "observation_t" not in wind
    assert mass["cycle_time"] == pd.Timestamp("2026-11-30 12:00")
    assert mass["station"] == "12345"
    assert mass["pressure_quality"] == mass["quality_q"] == wind["quality_u"] == 2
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


def test_qualified_aircraft_and_profiler_only():
    for descriptors in (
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
