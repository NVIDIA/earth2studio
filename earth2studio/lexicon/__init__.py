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

import warnings

from .ace import ACELexicon
from .arco import ARCO_ERA5Lexicon
from .cams import CAMSGlobalLexicon
from .camulator import CAMulatorLexicon
from .cbottle import CBottleLexicon
from .cds import CDS_ERA5Lexicon
from .cfs import CFSFluxLexicon, CFSLexicon
from .cmip6 import CMIP6Lexicon
from .cosmo import CosmoLexicon
from .dwd_synop import DWDSynopLexicon
from .dynamical import DynamicalLexicon
from .earthmover import (
    EarthmoverCustomLexicon,
    EarthmoverERA5Lexicon,
    EarthmoverIFSInitialConditionLexicon,
    EarthmoverIFSLexicon,
)
from .ecmwf import AIFSLexicon, IFSLexicon
from .gdas import GDASObsConvLexicon
from .gefs import GEFSLexicon, GEFSLexiconSel
from .gfs import GFSLexicon
from .ghcn import GHCNDailyLexicon, GHCNHourlyLexicon
from .goes import GOESLexicon
from .goes_glm import GOESGLMLexicon
from .himawari_ahi import HimawariAHILexicon
from .hrrr import HRRRFXLexicon, HRRRLexicon
from .ibtracs import IBTrACSLexicon
from .iem import IEM_ASOSLexicon
from .isd import ISDLexicon
from .jpss import JPSSATMSLexicon, JPSSCrISLexicon, JPSSLexicon
from .meteosat import MeteosatFCILexicon, MeteosatLILexicon
from .metop import (
    MetOpAMSUALexicon,
    MetOpAVHRRLexicon,
    MetOpIASILexicon,
    MetOpMHSLexicon,
)
from .mrms import MRMSLexicon
from .ncar import NCAR_ERA5Lexicon
from .nclimgrid import NClimGridLexicon
from .nnja import NNJAObsConvLexicon, NNJAObsSatLexicon, NNJAObsSatwndLexicon
from .opera import OPERALexicon
from .planetary_computer import (
    PlanetaryComputerECMWFOpenDataIFSLexicon,
    PlanetaryComputerGOESLexicon,
    PlanetaryComputerMODISFireLexicon,
    PlanetaryComputerOISSTLexicon,
    PlanetaryComputerSentinel3AODLexicon,
)
from .samudrace import SamudrACELexicon
from .ufs import GSIConventionalLexicon, GSISatelliteLexicon
from .wb2 import WB2ClimatetologyLexicon, WB2Lexicon


def __getattr__(name: str) -> type[object]:
    """Return deprecated lexicon aliases."""
    aliases = {
        "ARCOLexicon": ARCO_ERA5Lexicon,
        "CDSLexicon": CDS_ERA5Lexicon,
        "EarthMoverERA5Lexicon": EarthmoverERA5Lexicon,
        "EarthMoverIFSInitialConditionLexicon": EarthmoverIFSInitialConditionLexicon,
        "EarthMoverIFSLexicon": EarthmoverIFSLexicon,
    }
    if name in aliases:
        renamed = aliases[name].__name__
        warnings.warn(
            f"{name} has been renamed to {renamed} and will be removed in a future "
            "release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return aliases[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
