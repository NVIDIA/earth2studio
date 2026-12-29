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

"""Completeness gate for native DataArray model conformance coverage.

Every concrete export needs an existing mock-model conformance test or a specific
exemption pinned by its test. Discovery uses introspection rather than __all__,
which omits some public models. New exports cannot silently bypass this inventory.
Optional backend skips describe execution availability, not contract exemptions.
"""

from __future__ import annotations

import inspect
from types import ModuleType

import pytest

import earth2studio.models.dx as dx
import earth2studio.models.px as px
from earth2studio.models.dx.base import DiagnosticModel
from earth2studio.models.px.base import PrognosticModel


def _model_classes(module: ModuleType, base: type) -> dict[str, type]:
    return {
        name: obj
        for name in dir(module)
        if not name.startswith("_")
        for obj in [getattr(module, name)]
        if inspect.isclass(obj)
        and obj is not base
        and obj.__module__.startswith(f"{module.__name__}.")
    }


_PROGNOSTIC_CLASSES = _model_classes(px, PrognosticModel)
_DIAGNOSTIC_CLASSES = _model_classes(dx, DiagnosticModel)


@pytest.mark.parametrize(
    "model", [*_PROGNOSTIC_CLASSES.values(), *_DIAGNOSTIC_CLASSES.values()]
)
def test_model_seeding_only_through_set_rng(model: type) -> None:
    assert "seed" not in inspect.signature(model).parameters
    if hasattr(model, "load_model"):
        assert "seed" not in inspect.signature(model.load_model).parameters


@pytest.mark.parametrize(
    "name",
    [
        "ACE2p5ERA5",
        "ACE2p5ERA5_4Deg",
        "ACE2p5ERA5_6H",
        "ACE2SXSHiELD",
        "AIFSENS",
        "AIFS2ENS",
        "Atlas",
        "AtlasCRPS",
        "Aurora1p5Ensemble",
        "Aurora1p5Ensemble_6h",
        "CBottleVideo",
        "FCN3",
        "GenCastMini",
        "StormCast",
        "StormCastCONUS",
        "StormScopeGOES",
        "StormScopeGOESConditioned",
        "StormScopeMRMS",
        "StormScopeMeteosatEU",
        "UCast",
        "WeatherNext2",
        "WeatherNext2Cyclones",
        "WeatherNext2CyclonesMini",
        "CBottleInfill",
        "CBottleSR",
        "CBottleTCGuidance",
        "CorrDiff",
        "CorrDiffTaiwan",
        "HiROv2",
        "CorrDiffCMIP6",
        "CorrDiffCosmoEra5",
        "CorrDiffEra5Hrrr",
        "StormScopeDxNSRDB",
    ],
)
def test_stochastic_models_expose_set_rng(name: str) -> None:
    model = (_PROGNOSTIC_CLASSES | _DIAGNOSTIC_CLASSES)[name]
    parameters = inspect.signature(model.set_rng).parameters
    assert list(parameters) == ["self", "seed", "reset"]
    assert parameters["reset"].default is True


_PROGNOSTIC_CONFORMANT: set[str] = {
    "ACE2ERA5",
    "ACE2p5ERA5",
    "ACE2p5ERA5_4Deg",
    "ACE2p5ERA5_6H",
    "ACE2SXSHiELD",
    "AIFS",
    "AIFS2",
    "AIFS2ENS",
    "AIFSENS",
    "Atlas",
    "AtlasCRPS",
    "Aurora",
    "Aurora1p5",
    "Aurora1p5_6h",
    "CAMulator",
    "Aurora1p5Ensemble",
    "Aurora1p5Ensemble_6h",
    "CBottleVideo",
    "DataReplay",
    "DiagnosticWrapper",
    "DLESyM",
    "DLESyMAtmos",
    "DLESyMOcean",
    "DLESyMv0_ISCCP_ERA5",
    "DLESyMv0_ISCCP_ERA5Atmos",
    "DLESyMv0_ISCCP_ERA5Ocean",
    "DLWP",
    "FCN",
    "FCN3",
    "FengWu",
    "FuXi",
    "GenCastMini",
    "GraphCastOperational",
    "GraphCastSmall",
    "InterpCRPSDiT",
    "InterpModAFNO",
    "Pangu3",
    "Pangu6",
    "Pangu24",
    "Persistence",
    "SamudrACE",
    "SFNO",
    "StormCast",
    "StormCastCONUS",
    "StormScopeGOES",
    "StormScopeGOESConditioned",
    "StormScopeMRMS",
    "StormScopeMeteosatEU",
    "UCast",
    "WeatherNext2",
    "WeatherNext2Cyclones",
    "WeatherNext2CyclonesMini",
}

_PROGNOSTIC_EXEMPT: dict[str, str] = {
    "WeatherMesh5C": (
        "P10: physical-field hook edits cannot update the native latent and raise; "
        "test/models/px/test_weathermesh5c.py::test_weathermesh_conformance."
    ),
    "FuXiS2S": (
        "P13: ONNX graph samples internal perturbations without a seed API; "
        "test/models/px/test_fuxi_s2s.py::test_fuxi_s2s_conformance."
    ),
}

_DIAGNOSTIC_CONFORMANT: set[str] = {
    "CBottleInfill",
    "CBottleSR",
    "CBottleTCGuidance",
    "ClimateNet",
    "CorrDiff",
    "CorrDiffCMIP6",
    "CorrDiffCosmoEra5",
    "CorrDiffEra5Hrrr",
    "CorrDiffTaiwan",
    "DLESyMv0_ISCCP_ERA5Precip",
    "DerivedHDW",
    "DerivedPressureLevels",
    "DerivedRH",
    "DerivedRHDewpoint",
    "DerivedSurfacePressure",
    "DerivedTCWV",
    "DerivedVPD",
    "DerivedWS",
    "HiROv2",
    "Identity",
    "OrbitGlobalPrecip",
    "PrecipitationAFNO",
    "PrecipitationAFNOv2",
    "SolarRadiationAFNO1H",
    "SolarRadiationAFNO6H",
    "StormScopeDxNSRDB",
    "TCTrackerVitart",
    "TCTrackerWuDuan",
    "WindgustAFNO",
}
_DIAGNOSTIC_EXEMPT: dict[str, str] = {}


def _check_registration(
    discovered: dict[str, type],
    conformant: set[str],
    exempt: dict[str, str],
    registry_path: str,
) -> None:
    known = conformant | set(exempt)
    missing = set(discovered) - known
    assert not missing, (
        f"{sorted(missing)} are exported but not registered in {registry_path}. "
        "Add a model conformance test and a CONFORMANT entry, or a pinned exemption."
    )
    stale = known - set(discovered)
    assert not stale, f"{sorted(stale)} no longer exist; remove stale inventory entries"
    overlap = conformant & set(exempt)
    assert not overlap, f"{sorted(overlap)} are both conformant and exempt"
    assert all(reason.strip() for reason in exempt.values())


def test_prognostic_models_are_registered() -> None:
    _check_registration(
        _PROGNOSTIC_CLASSES,
        _PROGNOSTIC_CONFORMANT,
        _PROGNOSTIC_EXEMPT,
        "test/models/test_model_conformance.py",
    )


@pytest.mark.parametrize("model", _PROGNOSTIC_CLASSES.values())
def test_prognostic_execution_signatures(model: type) -> None:
    for name in ("__call__", "initialize", "step", "create_iterator"):
        parameters = list(
            inspect.signature(inspect.unwrap(getattr(model, name))).parameters.values()
        )
        assert all(
            p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters
        )
        assert parameters[0].name == "self"
        if name == "step":
            assert parameters[-1].name == "state"


def test_diagnostic_models_are_registered() -> None:
    _check_registration(
        _DIAGNOSTIC_CLASSES,
        _DIAGNOSTIC_CONFORMANT,
        _DIAGNOSTIC_EXEMPT,
        "test/models/test_model_conformance.py",
    )


@pytest.mark.parametrize("model", _DIAGNOSTIC_CLASSES.values())
def test_diagnostic_protocol_declarations(model: type) -> None:
    # Check every export even when its optional backend cannot be constructed.
    parameters = inspect.signature(model.__call__).parameters
    assert len(parameters) >= 2
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in parameters.values()
    )
    assert isinstance(inspect.getattr_static(model, "stochastic"), (bool, property))
    source_parameters = inspect.signature(model.default_sources).parameters
    assert list(source_parameters) == ["self"]


def test_rng_control_is_owned_by_model_wrappers() -> None:
    for model in [*_PROGNOSTIC_CLASSES.values(), *_DIAGNOSTIC_CLASSES.values()]:
        assert all(base.__name__ != "RNGMixin" for base in model.__mro__)
