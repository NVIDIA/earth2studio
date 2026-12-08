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

from collections.abc import Callable

import numpy as np

from .base import LexiconType


class GHCNDailyLexicon(metaclass=LexiconType):
    """NOAA's Global Historical Climatology Network Daily (GHCN-D) lexicon.

    This lexicon provides variable mappings for GHCN-Daily observation types.
    Metadata fields (station, time, lat, lon, elev) are defined in the
    GHCN data source schema.

    Note
    ----
    GHCN-D raw values use non-SI units (tenths of Celsius for temperatures,
    tenths of mm for precipitation). The modifier functions returned by
    ``get_item`` convert to Earth2Studio standard units (K for temperature,
    m for precipitation/snow depth).

    Additional resources:

    - https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt
    - https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily
    - https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/doc/GHCND_documentation.pdf
    - https://www.ncei.noaa.gov/oa/global-historical-climatology-network/
    """

    VOCAB: dict[str, str] = {
        "t2m_max": "TMAX",  # Daily maximum temperature at 2m (K)
        "t2m_min": "TMIN",  # Daily minimum temperature at 2m (K)
        "t2m": "TAVG",  # Daily average temperature at 2m (K)
        "d2m": "ADPT",  # Average dew point temperature at 2m (K)
        "r2m": "RHAV",  # Average relative humidity for the day (%)
        "tp": "PRCP",  # Daily total precipitation (m)
        "sf": "WESF",  # Water equivalent of snowfall (m)
        "sd": "WESD",  # Water equivalent of snow on the ground (m)
        "sde": "SNWD",  # Snow depth on the ground (m)
        "ws10m": "AWND",  # Average daily wind speed at 10m (m/s)
        "fg10m": "WSF2",  # Fastest 2-minute wind speed at 10m (m/s)
        "tcc": "ACMH",  # Average cloudiness midnight-midnight (fraction)
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str, Callable]:
        """Get item from GHCN vocabulary.

        Parameters
        ----------
        val : str
            Earth2Studio variable id.

        Returns
        -------
        tuple[str, Callable]
            - GHCN element code (e.g. ``"TMAX"``).
            - A modifier function that converts raw GHCN integer values to
              Earth2Studio standard units.
        """
        # Trigger KeyError for variables outside the vocabulary
        element = cls.VOCAB[val]

        if element in ("TMAX", "TMIN", "TAVG", "ADPT"):

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert tenths of degrees Celsius to Kelvin."""
                return x / 10.0 + 273.15

        elif element in ("PRCP", "WESF", "WESD"):

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert tenths of mm to meters."""
                return x / 10000.0

        elif element == "SNWD":

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert mm to meters."""
                return x / 1000.0

        elif element in ("AWND", "WSF2"):

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert tenths of m/s to m/s."""
                return x / 10.0

        elif element == "ACMH":

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert percent to fraction [0, 1]."""
                return x / 100.0

        elif element == "RHAV":

            def mod(x: np.ndarray) -> np.ndarray:
                """Identity — relative humidity already in percent."""
                return x

        else:

            def mod(x: np.ndarray) -> np.ndarray:
                """Identity (no conversion)."""
                return x

        return element, mod


class GHCNHourlyLexicon(metaclass=LexiconType):
    """NOAA's Global Historical Climatology Network Hourly (GHCNh) product lexicon.

    GHCNh is served as per-station parquet files with pre-parsed float columns
    (e.g. ``temperature``, ``wind_speed``).

    ``VOCAB`` maps each Earth2Studio variable to the corresponding GHCNh parquet
    column name, or ``None`` for variables derived from multiple columns
    (``u10m``, ``v10m``, ``tcc``).

    Note
    ----
    Additional resources:

    - https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
    """

    # Maps e2s variable name → GHCNh parquet column name (None = derived).
    VOCAB: dict[str, str | None] = {
        "t2m": "temperature",
        "d2m": "dew_point_temperature",
        "ws10m": "wind_speed",
        "fg10m": "wind_gust",
        "tp": "precipitation",
        "u10m": None,  # derived: wind_speed + wind_direction
        "v10m": None,  # derived: wind_speed + wind_direction
        "tcc": None,  # derived: sky_cover_layer_* columns
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str | None, Callable]:
        """Get item from GHCNh vocabulary.

        Parameters
        ----------
        val : str
            Earth2Studio variable id.

        Returns
        -------
        tuple[str | None, Callable]
            - GHCNh parquet column name, or ``None`` for derived variables.
            - Modifier function converting the raw column value to Earth2Studio
              standard units.
        """
        col = cls.VOCAB[val]  # raises KeyError for unknown variables

        if val in ("t2m", "d2m"):

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert °C to K."""
                return x + 273.15

        elif val == "tp":

            def mod(x: np.ndarray) -> np.ndarray:
                """Convert mm to m."""
                return x / 1000.0

        else:

            def mod(x: np.ndarray) -> np.ndarray:
                """Already in Earth2Studio units (m/s or fraction)."""
                return x

        return col, mod
