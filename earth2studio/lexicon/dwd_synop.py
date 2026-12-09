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


class DWDSynopLexicon(metaclass=LexiconType):
    """DWD SYNOP (``weather_reports``) BUFR product lexicon.

    Maps Earth2Studio variable ids to the WMO BUFR element short names in DWD
    SYNOP reports. NNJA conventional labels ``u``, ``v``, ``q``, ``t``, and
    ``pres`` use m/s, kg/kg, K, and Pa. Wind components and specific humidity
    (from dewpoint and station pressure) are derived by the data source and
    map to ``None`` here. ``pres`` is station pressure, never MSL pressure.
    Metadata fields (station, time, lat, lon, station_elev) are defined in the DWD data
    source schema. Precipitation is intentionally omitted for now: the SYNOP
    accumulation period is not disambiguated, so a single ``tp`` variable could
    mix incompatible accumulation windows.

    The height-qualified ids (``t2m``, ``d2m``, ``ws10m``/``u10m``/``v10m``)
    use explicit height-qualified elements or matching sensor heights. Missing
    heights assume nominal land-SYNOP heights (2 m temperature/humidity, 10 m wind);
    explicitly conflicting heights are omitted.

    Note
    ----
    Additional resources:

    - https://opendata.dwd.de/weather/weather_reports/synoptic/
    - https://confluence.ecmwf.int/display/ECC (BUFR element names)
    """

    VOCAB: dict[str, str | None] = {
        "u": None,
        "v": None,
        "q": None,
        "t": "airTemperature",
        "pres": "nonCoordinatePressure",
        "t2m": "airTemperature",
        "d2m": "dewpointTemperature",
        "ws10m": "windSpeed",
        "u10m": None,  # derived from windSpeed + windDirection
        "v10m": None,  # derived from windSpeed + windDirection
        "msl": "pressureReducedToMeanSeaLevel",
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str | None, Callable]:
        """Get item from the DWD SYNOP vocabulary.

        Parameters
        ----------
        val : str
            Earth2Studio variable id.

        Returns
        -------
        tuple[str | None, Callable]
            - The BUFR element short name, or ``None`` for derived variables.
            - A modifier function applied to the decoded values. Mapped DWD
              SYNOP BUFR observations are already in Earth2Studio target units
              (temperature K, wind speed m/s, pressure Pa; wind direction is
              decoded in degrees for the u/v derivation), so it is the identity.
        """
        key = cls.VOCAB[val]

        def identity(x: np.ndarray) -> np.ndarray:
            """Return values unchanged (already SI)."""
            return x

        return key, identity
