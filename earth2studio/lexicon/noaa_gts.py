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
from typing import Any

from earth2studio.lexicon.base import LexiconType


class NOAAGTSObsConvLexicon(metaclass=LexiconType):
    """Incoming NOAA GTS conventional observations in SI units.

    Temperature is sensible air temperature, not NCEP virtual temperature.
    Humidity and wind components may be derived by the decoder. Pressure is
    station pressure on surface rows, never mean sea-level pressure.

    Note
    ----
    https://wis2node.globaldata.nws.noaa.gov/collections/gtsdata
    """

    VOCAB = {
        "t": "bufr::air_temperature",
        "q": "bufr::specific_humidity",
        "u": "bufr::eastward_wind",
        "v": "bufr::northward_wind",
        "pres": "bufr::station_pressure",
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str, Callable[[Any], Any]]:
        """Return the decoder route and identity SI-unit modifier.

        Parameters
        ----------
        val : str
            Earth2Studio variable name.

        Returns
        -------
        tuple[str, Callable]
            Decoder route and modifier; conversion occurs during decoding.
        """
        return cls.VOCAB[val], lambda value: value
