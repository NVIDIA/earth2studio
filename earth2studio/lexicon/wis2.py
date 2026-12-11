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

import pandas as pd

from .base import LexiconType


class WIS2ObsConvLexicon(metaclass=LexiconType):
    """WIS2 conventional variables normalized to NNJA units.

    Wind components are in m/s, specific humidity in kg/kg, sensible air
    temperature in K, and station/level pressure in Pa. Humidity derivation and
    wind decomposition are performed by the BUFR decoder.
    """

    VOCAB = {
        "u": "bufr::wind::u",
        "v": "bufr::wind::v",
        "q": "bufr::specific_humidity",
        "t": "bufr::air_temperature",
        "pres": "bufr::pressure",
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str, Callable]:
        """Return the normalized source key and identity modifier."""

        def modifier(frame: pd.DataFrame) -> pd.DataFrame:
            return frame

        return cls.VOCAB[val], modifier
