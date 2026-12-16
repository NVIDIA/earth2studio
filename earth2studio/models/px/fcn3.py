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
import json
from collections.abc import Generator
from copy import deepcopy
from datetime import datetime
from typing import Any

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data.base import DataSource
from earth2studio.models.auto import AutoModelMixin, Package
from earth2studio.models.batch import batch_func
from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.models.utils import fork_rng
from earth2studio.utils import (
    coord_array,
    coord_array_like,
    handshake_dataarray,
    handshake_nonempty,
    handshake_time,
)
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.time import timearray_to_datetime
from earth2studio.utils.type import CoordinateSystem, CoordSystem

try:
    import torch_harmonics
    from makani.models.model_package import load_model_package
    from packaging.version import Version

    if Version(torch_harmonics.__version__) >= Version("0.8.1"):
        from torch_harmonics.disco import cuda_kernels_is_available

        _cuda_extension_available = cuda_kernels_is_available()
    else:
        from importlib.util import find_spec

        _cuda_extension_available = find_spec("disco_cuda_extension") is not None
except ImportError:
    OptionalDependencyFailure("fcn3")
    load_model_package = None
    _cuda_extension_available = False

# torch-harmonics divides DISCO filter basis function k by its norm s_k. Up to 0.9.0
# the divisor was s_k + eps, which the released FCN3 checkpoints were trained with
_LEGACY_DISCO_EPS = 1e-9
_LEGACY_DISCO_UNTIL = "0.9.1"


VARIABLES = [
    "u10m",
    "v10m",
    "u100m",
    "v100m",
    "t2m",
    "msl",
    "tcwv",
    "u50",
    "u100",
    "u150",
    "u200",
    "u250",
    "u300",
    "u400",
    "u500",
    "u600",
    "u700",
    "u850",
    "u925",
    "u1000",
    "v50",
    "v100",
    "v150",
    "v200",
    "v250",
    "v300",
    "v400",
    "v500",
    "v600",
    "v700",
    "v850",
    "v925",
    "v1000",
    "z50",
    "z100",
    "z150",
    "z200",
    "z250",
    "z300",
    "z400",
    "z500",
    "z600",
    "z700",
    "z850",
    "z925",
    "z1000",
    "t50",
    "t100",
    "t150",
    "t200",
    "t250",
    "t300",
    "t400",
    "t500",
    "t600",
    "t700",
    "t850",
    "t925",
    "t1000",
    "q50",
    "q100",
    "q150",
    "q200",
    "q250",
    "q300",
    "q400",
    "q500",
    "q600",
    "q700",
    "q850",
    "q925",
    "q1000",
]


@torch.no_grad()
def _restore_legacy_disco_norm(model: torch.nn.Module) -> int:
    """Rescale, in place, the DISCO weights of a makani FCN3 trained with
    torch-harmonics <= 0.9.0 so that it runs unchanged on torch-harmonics >= 0.9.1.

    For mean normalization, the old filters are the new ones times
    ``max(s_k, eps) / (s_k + eps)`` per basis function.
    Filters and weights enter the convolution as a product, so the same factor on
    the weights reproduces the trained operator.

    Parameters
    ----------
    model : torch.nn.Module
        makani model package holding the FCN3 network and its ``params``

    Returns
    -------
    int
        Number of rescaled DISCO convolutions
    """
    from makani.models.networks.fourcastnet3 import (
        DiscreteContinuousDecoder,
        DiscreteContinuousEncoder,
        NeuralOperatorBlock,
    )
    from torch_harmonics.disco.convolution import _precompute_convolution_tensor_s2
    from torch_harmonics.quadrature import precompute_latitudes

    model_grid = model.params.get("model_grid_type", "equiangular")
    sht_grid = model.params.get("sht_grid_type", "legendre-gauss")
    # Input and output grid of the DISCO convolution each makani module owns
    grids = {
        DiscreteContinuousEncoder: (model_grid, sht_grid),
        DiscreteContinuousDecoder: (model_grid, model_grid),  # follows the upsampling
        NeuralOperatorBlock: (sht_grid, sht_grid),
    }
    count = 0
    for owner in model.modules():
        for conv in owner.children():
            if isinstance(conv, torch_harmonics.DiscreteContinuousConvS2):
                grid_in, grid_out = grids[type(owner)]
                # Unnormalized filters, the only place torch-harmonics exposes them
                idx, vals, _ = _precompute_convolution_tensor_s2(
                    (conv.nlat_in, conv.nlon_in),
                    (conv.nlat_out, conv.nlon_out),
                    conv.filter_basis,
                    grid_in=grid_in,
                    grid_out=grid_out,
                    theta_cutoff=conv.theta_cutoff,
                    basis_norm_mode="none",
                )
                # s_k: quadrature of |filter| over the input, mean over output lats
                quad = precompute_latitudes(conv.nlat_in, grid=grid_in)[1].double()
                vals = vals.double().abs() * quad[idx[2] // conv.nlon_in]
                norm = torch.zeros(conv.kernel_size, dtype=vals.dtype)
                norm.index_add_(0, idx[0], vals).div_(2 * conv.nlon_in * conv.nlat_out)
                gain = norm.clamp_min(_LEGACY_DISCO_EPS) / (norm + _LEGACY_DISCO_EPS)
                conv.weight.mul_(gain.to(conv.weight))
                count += 1
    return count


@check_optional_dependencies()
class FCN3(torch.nn.Module, AutoModelMixin, PrognosticMixin):
    """FourCastNet 3 advances global weather modeling by implementing a scalable,
    geometric machine learning (ML) approach to probabilistic ensemble forecasting.
    The approach is designed to respect spherical geometry and to accurately model the
    spatially correlated probabilistic nature of the problem, resulting in stable
    spectra and realistic dynamics across multiple scales.

    FourCastNet 3 is a global probabilistic prognostic model.
    It operates on a 0.25 degree lat-lon grid (both poles included)
    equirectangular grid with 72 variables.

    Note
    ----
    For more information see the following references:

    - https://arxiv.org/abs/2507.12144v2
    - https://arxiv.org/abs/2402.16845
    - https://huggingface.co/nvidia/fourcastnet3
    - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/earth-2/models/fourcastnet3

    Parameters
    ----------
    core_model : torch.nn.Module
        Core PyTorch model with loaded weights
    variables : np.array, optional
        Variables associated with model, by default 72 variable model.

    Badges
    ------
    region:global class:medium-range product:wind product:temp product:atmos year:2025 gpu:80gb
    provider:nvidia backend:pytorch
    """

    def __init__(
        self,
        core_model: torch.nn.Module,
        variables: np.array = np.array(VARIABLES),
    ):
        super().__init__()
        self.model = core_model
        self.variables = np.array(variables, copy=True)
        self.register_buffer("device_buffer", torch.empty(0))
        if "2d" in self.variables:
            self.variables[self.variables == "2d"] = "d2m"

    def __str__(self) -> str:
        return "fcn3"

    stochastic = True
    _rng: torch.Generator | None = None

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Set the underlying FCN3 model's RNG

        Parameters
        ----------
        seed : int
            Seed for the RNG
        reset : bool, optional
            Whether to reset the state of the RNG, by default True
        """
        if reset or self._rng is None:
            self._rng = torch.Generator().manual_seed(seed)

    def default_sources(self) -> DataSource:
        """Recommend ARCO ERA5 initial conditions.

        Returns
        -------
        DataSource
            Raw ARCO ERA5 source for the input slot.
        """
        from earth2studio.data import ARCO_ERA5

        return ARCO_ERA5()

    def input_coords(self) -> CoordinateSystem:
        """Input coordinate system of the prognostic model.

        Returns
        -------
        CoordinateSystem
            Allocation-free DataArray input signature for one frame on the
            registered 0.25 degree grid.
        """
        return coord_array(
            ("batch", "time", "lead_time", "variable", "lat", "lon"),
            {
                "lead_time": np.array([np.timedelta64(0, "h")]),
                "variable": self.variables,
            },
            dynamic=("batch", "time"),
            grid="latlon-0.25deg",
        )

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the prognostic model.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate signature or DataArray to validate and transform.

        Returns
        -------
        CoordinateSystem
            Allocation-free DataArray output signature for the next six-hour
            forecast.
        """
        handshake_time(input_coords, allow_dynamic=True)
        handshake_time(input_coords, "lead_time")
        lead = input_coords.lead_time.values
        handshake_dataarray(
            input_coords.assign_coords(lead_time=lead - lead[-1]), self.input_coords()
        )
        return coord_array_like(
            input_coords, {"lead_time": lead + np.timedelta64(6, "h")}
        )

    @classmethod
    def load_default_package(cls) -> Package:
        """Load prognostic package"""
        package = Package(
            "hf://nvidia/fourcastnet3@76ef0c60237e458b33196ba027134e27f3fc4538",
            cache_options={
                "cache_storage": Package.default_cache("fcn3"),
                "same_names": True,
            },
        )
        return package

    @classmethod
    @check_optional_dependencies()
    def load_model(
        cls,
        package: Package,
        variables: list = VARIABLES,
        legacy_disco_norm: bool = True,
    ) -> PrognosticModel:
        """Load prognostic from package

        Parameters
        ----------
        package : Package
            Package to load model from
        variables : list, optional
            Model variable override, by default VARIABLES for FCN3 72 channel
        legacy_disco_norm : bool, optional
            Whether the checkpoint was trained with torch-harmonics <= 0.9.0, as the
            released FCN3 checkpoints were. Later versions normalize the DISCO
            convolution filters slightly differently, with those the DISCO weights
            are rescaled once on load for mean normalization to reproduce the
            trained model. Other normalization modes are left unchanged with a
            warning; their legacy normalization is not restored. Set to False
            for checkpoints trained with torch-harmonics >= 0.9.1, by default True.
            To opt out for a custom checkpoint, use
            ``FCN3.load_model(Package(path), legacy_disco_norm=False)`` instead of
            ``FCN3.from_pretrained(path)``.

        Returns
        -------
        PrognosticModel
            Prognostic model
        """

        if not _cuda_extension_available:
            logger.warning(
                "torch-harmonics disco CUDA extension is not available.\n"
                "FCN3 run on GPU/CUDA will be slower.\n"
                "Please install torch-harmonics in the following way:\n"
                "export FORCE_CUDA_EXTENSION=1\n"
                "pip install --no-build-isolation torch-harmonics"
            )
        model = load_model_package(package)
        if legacy_disco_norm and Version(torch_harmonics.__version__) >= Version(
            _LEGACY_DISCO_UNTIL
        ):
            norm_mode = model.params.get("filter_basis_norm_mode", "mean")
            if norm_mode == "mean":
                count = _restore_legacy_disco_norm(model)
                logger.info(
                    f"Rescaled {count} DISCO convolutions to the filter normalization "
                    f"of torch-harmonics < {_LEGACY_DISCO_UNTIL}, which FCN3 was trained "
                    f"with (installed: {torch_harmonics.__version__})."
                )
            else:
                logger.warning(
                    f"Skipping legacy DISCO correction for filter_basis_norm_mode="
                    f"{norm_mode!r}: only mean normalization is supported. Weights "
                    "are unchanged; legacy normalization has not been restored."
                )
        model.eval()

        # Load variables
        config_path = package.get("config.json")
        with open(config_path) as f:
            config = json.load(f)
            variables = config["channel_names"]

        variables = np.array(variables)

        return cls(model, variables=variables)

    def _get_internal_state(self, ensemble_index: int, time_index: int) -> torch.Tensor:
        """Get the internal RNG state for the given ensemble and time index

        Parameters
        ----------
        ensemble_index : int
            Ensemble index
        time_index : int
            Time index
        """
        return self._internal_noise_states[ensemble_index][time_index]

    def _set_internal_state(self, ensemble_index: int, time_index: int) -> None:
        """Set the internal RNG state for the given ensemble and time index

        Parameters
        ----------
        ensemble_index : int
            Ensemble index
        time_index : int
            Time index
        """
        self._internal_noise_states[ensemble_index][time_index] = (
            self.model.model.preprocessor.get_internal_state(tensor=True)
        )
        return

    def _reset_internal_state(self, num_ensemble: int, num_time: int) -> None:
        """Reset the internal RNG state for the given number of ensembles and time steps

        Parameters
        ----------
        num_ensemble : int
            Number of ensembles
        num_time : int
            Number of time steps
        """
        _internal_noise_states = [
            [None for _ in range(num_time)] for _ in range(num_ensemble)
        ]
        for i in range(num_ensemble):
            for j in range(num_time):
                self.model.model.preprocessor.update_internal_state(replace_state=True)
                _internal_noise_states[i][j] = (
                    self.model.model.preprocessor.get_internal_state(tensor=True)
                )
        self._internal_noise_states = _internal_noise_states

    @torch.inference_mode()
    def _forward_tensor(
        self,
        x: torch.Tensor,
        coords: CoordSystem,
    ) -> torch.Tensor:
        x = x.clone().squeeze(2)

        # For normalization, we will use both z-normalization and minmax normalization
        # The center/scale and min/max should be constructed to only apply to the correct variables, respectively.
        # See `load_model` for more details.
        for j, _ in enumerate(coords["batch"]):
            for i, t in enumerate(coords["time"]):
                # Get the noise state for the batch index
                noise_state = self._get_internal_state(j, i)
                self.model.model.preprocessor.set_internal_state(noise_state)

                # https://github.com/NVIDIA/modulus-makani/blob/933b17d5a1ebfdb0e16e2ebbd7ee78cfccfda9e1/makani/third_party/climt/zenith_angle.py#L197
                # Requires time zone data
                t = [
                    datetime.fromisoformat(dt.isoformat() + "+00:00")
                    for dt in timearray_to_datetime(t + coords["lead_time"])
                ]
                with torch.autocast(
                    device_type=x.device.type,
                    dtype=(
                        torch.bfloat16 if _cuda_extension_available else torch.float32
                    ),
                ):
                    x[j, i : i + 1] = self.model(
                        x[j, i : i + 1], t, normalized_data=False, replace_state=False
                    )
                self._set_internal_state(j, i)

        x = x.unsqueeze(2)
        return x

    @batch_func()
    def _step(self, x: xr.DataArray, reset: bool = False) -> xr.DataArray:
        signature = self.output_coords(x)
        handshake_time(x)
        tensor, coords = x.e2s.to_torch()
        tensor = tensor.to(self.device_buffer.device)
        if reset:
            self._reset_internal_state(x.sizes["batch"], x.sizes["time"])
        result = from_torch(
            self._forward_tensor(tensor, coords), signature, name=x.name
        )
        result.encoding = x.encoding.copy()
        return result

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Sample a six-hour forecast with freshly initialized core noise states.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``.

        Returns
        -------
        xr.DataArray
            First forecast matching ``output_coords(x)``, without iterator
            hooks. Use ``initialize`` to retain noise state for continuation.
        """
        return self.initialize(x)[0]

    def initialize(self, x: xr.DataArray) -> tuple[xr.DataArray, dict[str, Any]]:
        """Compute the first prediction and capture core noise and rollout RNG state.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``.

        Returns
        -------
        tuple[xr.DataArray, dict[str, Any]]
            First six-hour forecast and continuation seed and core noise fields.
            Iterator hooks are not applied.
        """
        handshake_nonempty(x)
        seed = int(torch.randint(2**31, (), generator=self._rng).item())
        return self._forward(x, {"seed": seed, "noise": None})

    def _forward(
        self, x: xr.DataArray, state: dict[str, Any]
    ) -> tuple[xr.DataArray, dict[str, Any]]:
        seed = state["seed"]
        with fork_rng(seed, self.device_buffer.device):
            self.model.set_rng(reset=True, seed=seed)
            if state["noise"] is not None:
                self._internal_noise_states = deepcopy(state["noise"])
            y = self._step(x, reset=state["noise"] is None)
        return y, {
            "seed": (seed + 1) % 2**31,
            "noise": deepcopy(self._internal_noise_states),
        }

    def step(
        self, y: xr.DataArray, state: dict[str, Any]
    ) -> tuple[xr.DataArray, dict[str, Any]]:
        """Advance from a forecast and explicit noise state, without altering either.

        Parameters
        ----------
        y : xr.DataArray
            Previous forecast, including any caller-applied edits.
        state : dict[str, Any]
            Continuation seed and core noise fields from ``initialize`` or ``step``.

        Returns
        -------
        tuple[xr.DataArray, dict[str, Any]]
            Next six-hour forecast and updated state, without iterator hooks.
        """
        return self._forward(y, state)

    def create_iterator(self, x: xr.DataArray) -> Generator[xr.DataArray, None, None]:
        """Yield six-hour forecasts starting with the first prediction.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``.

        Yields
        ------
        xr.DataArray
            Forecasts after the rear hook. The front hook runs before subsequent
            steps; both hooks feed recurrence directly.
        """
        return self._default_create_iterator(x)
