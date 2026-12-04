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

import contextlib
import random
from collections.abc import Generator
from copy import deepcopy
from typing import Any, Literal

import cftime
import numpy as np
import pandas as pd
import torch
import xarray as xr

from earth2studio.data import ACE2ERA5Data, ACE2p5ERA5Data, ACE2SXSHiELDData
from earth2studio.data.base import DataSource
from earth2studio.grids import resolve_grid
from earth2studio.lexicon.ace import ACELexicon
from earth2studio.models.auto import AutoModelMixin, Package
from earth2studio.models.batch import batch_func
from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.utils.coords import (
    coord_array,
    coord_array_like,
    handshake_coords,
    handshake_dataarray,
    handshake_dim,
    handshake_nonempty,
    handshake_size,
    handshake_time,
)
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import CoordinateSystem, CoordSystem

try:
    # Optional dependency: FME
    from fme.ace.data_loading.batch_data import BatchData, PrognosticState
    from fme.ace.stepper.single_module import Stepper, load_stepper
except ImportError:
    OptionalDependencyFailure("ace2")
    BatchData = Any
    PrognosticState = Any
    Stepper = Any


def _npdatetime64_to_cftime(dt64_array: np.ndarray) -> np.ndarray:
    """Convert np.datetime64[...] array to cftime.DatetimeProlepticGregorian array
    (vectorized). Only supports up to seconds precision."""

    if len(dt64_array.shape) > 1:
        # Flatten the array before applying conversion
        return_shape = list(dt64_array.shape)
        dt64_array = dt64_array.reshape(-1)
    else:
        return_shape = None

    dt_index = pd.to_datetime(dt64_array)

    years = dt_index.year
    months = dt_index.month
    days = dt_index.day
    hours = dt_index.hour
    minutes = dt_index.minute
    seconds = dt_index.second

    result = np.fromiter(
        (
            cftime.DatetimeProlepticGregorian(y, m, d, H, M, S)
            for y, m, d, H, M, S in zip(years, months, days, hours, minutes, seconds)
        ),
        dtype=object,
        count=len(dt64_array),
    )

    if return_shape is not None:
        result = result.reshape(return_shape)
    return result


def _cftime_to_npdatetime64(cftime_array: np.ndarray) -> np.ndarray:
    """Convert cftime.DatetimeProlepticGregorian array to np.datetime64[s] array
    (vectorized-safe). Only supports up to seconds precision. Out-of-range years become
    NaT.
    """

    def _convert_single(t: cftime.DatetimeProlepticGregorian) -> np.datetime64:
        if not (1678 <= t.year <= 2261):
            return np.datetime64("NaT")
        return np.datetime64(
            f"{t.year:04d}-{t.month:02d}-{t.day:02d}T"
            f"{t.hour:02d}:{t.minute:02d}:{t.second:02d}"
        )

    vec_convert = np.vectorize(_convert_single, otypes=["datetime64[s]"])
    return vec_convert(cftime_array)


def _indexed_seed(rollout_seed: int, index: int) -> int:
    """Derive the noise seed for step ``index`` of one rollout.

    Parameters
    ----------
    rollout_seed : int
        Seed drawn once when the rollout is initialized.
    index : int
        Zero-based step within that rollout.

    Returns
    -------
    int
        Seed for that step. The same pair always reproduces it.
    """
    generator = torch.Generator()
    generator.manual_seed(int(rollout_seed))
    draws = torch.randint(0, 2**31 - 1, (index + 1,), generator=generator)
    return int(draws[-1].item())


@contextlib.contextmanager
def _fork_global_rng(seed: int) -> Generator[None]:
    """Seed the global generators fme reads, then restore them.

    fme's ``randn`` helpers call ``torch.randn`` with no generator argument.
    The fork covers the Torch state on CPU and CUDA. NumPy and the Python
    ``random`` module are saved and restored around the same block.
    """
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            if devices:
                torch.cuda.manual_seed_all(int(seed))
            np.random.seed(int(seed) % (2**32))
            random.seed(int(seed))
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


@check_optional_dependencies()
class ACE2ERA5(torch.nn.Module, AutoModelMixin, PrognosticMixin):
    """ACE2-ERA5 prognostic model wrapper.

    ACE2 (Ai2 Climate Emulator v2) is a 450M-parameter autoregressive emulator
    with 6-hour time steps, 1-degree horizontal resolution, and eight vertical
    layers that exactly conserves global dry air mass and moisture and can be
    stepped stably for arbitrarily many steps. ACE2-ERA5 was trained on the ERA5
    dataset and requires forcing data during rollout, which the caller supplies
    explicitly to ``initialize`` and ``step`` (see ``default_sources`` for the
    recommended source). This wrapper makes use of the ``fme`` package to run model
    forward passes.

    Parameters
    ----------
    stepper : Stepper
        ACE2-ERA5 fme.ace.stepper.single_module.Stepper instance loaded from a checkpoint.
    dt : numpy.timedelta64, optional
        Model timestep used to advance lead time coordinates, by default 6 hours.

    References
    ----------

    - ACE2-ERA5 paper: https://arxiv.org/abs/2411.11268v1
    - ACE2 code: https://github.com/ai2cm/ace
    - Huggingface: https://huggingface.co/allenai/ACE2-ERA5

    Notes
    -----
    For throughput-sensitive GPU inference, enabling TensorFloat-32 matmul kernels
    before importing PyTorch can improve performance on supported NVIDIA GPUs:

        export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

    For in-process control, this can also be enabled with:

        torch.set_float32_matmul_precision("high")

    Both settings trade some float32 matmul precision for faster matrix operations;
    the environment variable is a process-wide cuBLAS override.

    Warning
    -------
    This model may only be used with input data on the GPU device that the model was
    loaded on. Specifically, the data must be on the same device as whatever
    ``torch.cuda.current_device()`` was set to when the model package was loaded.

    Badges
    ------
    region:global class:climate product:wind product:precip product:temp product:atmos
    product:ocean product:land year:2024 gpu:40gb
    provider:ai2 backend:pytorch
    """

    # Registered grid of the horizontal domain. Subclasses on another grid override it.
    _GRID: str = "gaussian-f90"

    def __init__(
        self,
        stepper: Stepper,
        dt: np.timedelta64 = np.timedelta64(6, "h"),
    ):
        super().__init__()

        # Load fme stepper and cache useful metadata
        self.stepper = stepper
        self.register_buffer("device_buffer", torch.empty(0))

        # timestep (lead time increment)
        self._dt = dt

        # Variable layouts
        # Inputs expected by stepper (may include prognostic + forcing variables)
        in_vars = list(self.stepper.prognostic_names) + list(
            self.stepper._input_only_names
        )
        # Outputs predicted by stepper
        out_vars = list(self.stepper.out_names)

        # Use shared lexicon
        self.lexicon = ACELexicon

        # Establish internal variable orders
        self._all_in_variables_fme = sorted(set(in_vars))
        self._all_in_variables_e2s = [
            self.lexicon.get_e2s_from_fme(v) for v in self._all_in_variables_fme
        ]

        self._all_out_variables_fme = out_vars
        self._all_out_variables_e2s = [
            self.lexicon.get_e2s_from_fme(v) for v in self._all_out_variables_fme
        ]

        self._forcing_vars_fme = sorted(self.stepper._input_only_names)
        if (
            "surface_temperature" in self._all_out_variables_fme
            and "surface_temperature" not in self._forcing_vars_fme
        ):
            # ACE2 reuses surface_temperature for both skin temperature of land and ocean
            # `self.stepper._input_only_names` is computed by fme as the set difference of input and prognostic variables,
            # which accidentally drops surface_temperature, so we reinject it here
            self._forcing_vars_fme.append("surface_temperature")
        self._forcing_vars_e2s = [
            self.lexicon.get_e2s_from_fme(v) for v in self._forcing_vars_fme
        ]
        self._prog_vars_fme = sorted(self.stepper.prognostic_names)
        self._prog_vars_e2s = [
            self.lexicon.get_e2s_from_fme(v) for v in self._prog_vars_fme
        ]

        # Grid handling
        self.lat = resolve_grid(self._GRID).coords()["lat"].values
        self.lon = resolve_grid(self._GRID).coords()["lon"].values

    def input_coords(self) -> CoordinateSystem:
        """Input coordinate system of the prognostic model.

        Returns
        -------
        CoordinateSystem
            Allocation-free DataArray input signature.
        """
        coords = coord_array(
            ("batch", "time", "lead_time", "variable", "lat", "lon"),
            {
                "lead_time": np.array(
                    [np.timedelta64(0, "h")], dtype="timedelta64[ns]"
                ),
                "variable": np.array(self._prog_vars_e2s, dtype=object),
            },
            dynamic=("batch", "time"),
            grid=self._GRID,
        )
        return coords

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the prognostic model.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate signature or DataArray to validate and transform.

        Returns
        -------
        CoordinateSystem
            Allocation-free DataArray output signature.
        """
        handshake_time(input_coords, allow_dynamic=True)
        handshake_time(input_coords, "lead_time")
        lead = input_coords.lead_time
        handshake_dataarray(
            input_coords.assign_coords(lead_time=lead.values - lead.values[-1]),
            self.input_coords(),
        )
        return coord_array_like(
            input_coords,
            {
                "lead_time": lead.values + self._dt,
                "variable": np.array(self._all_out_variables_e2s),
            },
        )

    @classmethod
    def load_default_package(cls) -> Package:
        """Load default ACE2-ERA5 package from HuggingFace."""
        return Package(
            "hf://allenai/ACE2-ERA5",
            cache_options={
                "cache_storage": Package.default_cache("ace2era5"),
                "same_names": True,
            },
        )

    @classmethod
    @check_optional_dependencies()
    def load_model(
        cls,
        package: Package,
        dt: np.timedelta64 = np.timedelta64(6, "h"),
    ) -> PrognosticModel:
        """Load ACE2-ERA5 prognostic model from a package.

        Parameters
        ----------
        package : Package
            Package to load the model checkpoint from.
        dt : numpy.timedelta64, optional
            Timestep for advancing lead time coordinates, by default 6 hours.

        Returns
        -------
        PrognosticModel
            ACE2-ERA5 prognostic model
        """
        checkpoint_path = package.resolve("ace2_era5_ckpt.tar")
        stepper = load_stepper(checkpoint_path)
        return cls(
            stepper=stepper,
            dt=dt,
        )

    def _tensor_to_batch_data(
        self,
        x: torch.Tensor,
        coords: CoordSystem,
        forcing_x: torch.Tensor,
        forcing_coords: CoordSystem,
    ) -> tuple[BatchData, PrognosticState]:
        """Pack Earth2Studio (x, coords) into fme BatchData/PrognosticState.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        coords : CoordSystem
            Input coordinate system
        forcing_x : torch.Tensor
            Forcing tensor
        forcing_coords : CoordSystem
            Forcing coordinate system

        Returns
        -------
        tuple[BatchData, PrognosticState]
            Packed fme BatchData/PrognosticState
        """

        # Input validation
        handshake_dim(coords, ("batch", "time", "lead_time", "variable", "lat", "lon"))

        for c in ["batch", "time", "lat", "lon"]:
            handshake_coords(coords, forcing_coords, c)

        # Flatten the time and batch dimensions
        b, t, lt, v, lat, lon = x.shape
        x = x.reshape(b * t, lt, v, lat, lon)
        forcing_x = forcing_x.reshape(
            b * t,
            len(forcing_coords["lead_time"]),
            len(forcing_coords["variable"]),
            lat,
            lon,
        )

        # Build data dict with shape [batch, n_times, *domain]
        forcing_data: dict[str, torch.Tensor] = {}
        state_data: dict[str, torch.Tensor] = {}
        for fme_name in self._all_in_variables_fme:
            e2s_name = self.lexicon.get_e2s_from_fme(fme_name)
            if fme_name == "surface_temperature":
                # Skin temperature is used as both forcing and prognostic, depending on if over land or ocean
                state_idx = list(coords["variable"]).index(e2s_name)
                forcing_idx = list(forcing_coords["variable"]).index(e2s_name)
                forcing_data[fme_name] = forcing_x[:, :, forcing_idx, ...]
                state_data[fme_name] = x[:, :, state_idx, ...]
            elif fme_name in self._forcing_vars_fme:
                j = list(forcing_coords["variable"]).index(e2s_name)
                forcing_data[fme_name] = forcing_x[:, :, j, ...]
            else:
                j = list(coords["variable"]).index(e2s_name)
                state_data[fme_name] = x[:, :, j, ...]

        # Pass a time array and hc_dims to initialize BatchData on device
        times_forcing = np.tile(
            coords["time"][:, None] + forcing_coords["lead_time"][None, :], (b, 1)
        )
        times_state = np.tile(
            coords["time"][:, None] + coords["lead_time"][None, :], (b, 1)
        )
        time_da_forcing = xr.DataArray(
            _npdatetime64_to_cftime(times_forcing), dims=["sample", "time"]
        )
        time_da_state = xr.DataArray(
            _npdatetime64_to_cftime(times_state), dims=["sample", "time"]
        )
        hc_dims = ["lat", "lon"]
        forcing_data = BatchData.new_on_device(
            data=forcing_data,
            time=time_da_forcing,
            labels=[set()],
            horizontal_dims=hc_dims,
        )
        state_data = BatchData.new_on_device(
            data=state_data, time=time_da_state, horizontal_dims=hc_dims, labels=[set()]
        )
        return forcing_data, PrognosticState(state_data)

    def _batch_data_to_tensor(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert fme BatchData/PrognosticState back to (x, coords) tensor pair.

        Parameters
        ----------
        data : dict[str, torch.Tensor]
            Dictionary of fme BatchData/PrognosticState data

        Returns
        -------
        torch.Tensor
            Predicted data in (x, coords) tensor format
        """
        pred_vars = self._all_out_variables_fme
        y_list = [data[name] for name in pred_vars]
        # Each element shape: [batch, 1, *domain]; stack along variable position
        y = torch.stack(y_list, dim=2)  # -> [batch, 1, variable, *domain]
        # Add explicit lead_time dim of size 1 at index 2 (after time)
        y = y.unsqueeze(2)
        return y

    @torch.inference_mode()
    def _forward(
        self,
        x: torch.Tensor,
        coords: CoordSystem,
        forcing_x: torch.Tensor,
        forcing_coords: CoordSystem,
    ) -> tuple[torch.Tensor, CoordSystem]:
        """Run one prognostic step using fme predict_paired API.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        coords : CoordSystem
            Input coordinate system

        Returns
        -------
        tuple[torch.Tensor, CoordSystem]
            Output tensor and coordinate system 6 hours in the future
        """

        # Validate input lead_time
        handshake_size(coords, "lead_time", 1)

        # Prepare inputs for fme stepper
        forcing_batch, ic = self._tensor_to_batch_data(
            x, coords.copy(), forcing_x, forcing_coords
        )

        # Predict one step forward
        paired, _ = self.stepper.predict_paired(ic, forcing_batch)
        y = self._batch_data_to_tensor(paired.prediction)
        y = y.reshape(
            x.shape[0], x.shape[1], 1, len(self._all_out_variables_e2s), *x.shape[-2:]
        )
        out_coords = coords.copy()
        out_coords["lead_time"] = coords["lead_time"] + self._dt
        out_coords["variable"] = np.array(self._all_out_variables_e2s)
        return y, out_coords

    def _predict(self, x: xr.DataArray, forcing: xr.DataArray) -> xr.DataArray:
        """Runs one prognostic step using fme predict_paired API.

        Parameters
        ----------
        x : xr.DataArray
            Prognostic state on the declared grid, with arbitrary leading dimensions.

        Returns
        -------
        xr.DataArray
            Prognostic and diagnostic fields one timestep in the future.
        """
        signature = self.output_coords(x)
        handshake_time(x)
        self._validate_forcing(x, forcing)
        if not bool(np.isfinite(forcing.data).all()):
            raise ValueError("Forcing must be finite")
        name, encoding = x.name, deepcopy(x.encoding)
        x, restore = batch_func()._compress_array(self, x)
        forcing, _ = batch_func()._compress_array(self, forcing)
        signature = self.output_coords(x)
        tensor, coords = x.e2s.to_torch()
        # FME's ACE2 checkpoint expects float32 state and forcing tensors.
        tensor = tensor.to(device=self.device_buffer.device, dtype=torch.float32)
        forcing_tensor, forcing_coords = forcing.e2s.to_torch()
        out, _ = self._forward(
            tensor.clone(),
            coords,
            forcing_tensor.to(device=tensor.device, dtype=tensor.dtype).clone(),
            forcing_coords,
        )
        result = from_torch(out, signature, name=name)
        result.attrs = deepcopy(result.attrs)
        result.encoding = encoding
        return restore(result)

    def forcing_coords(self) -> CoordinateSystem:
        """Describe external forcing at the input and forecast times.

        Returns
        -------
        CoordinateSystem
            Allocation-free initial forcing signature with both boundary
            frames. Subsequent steps consume only the new forecast-time frame.
        """
        return coord_array_like(
            self.input_coords(),
            {"variable": self._forcing_vars_e2s, "lead_time": np.arange(2) * self._dt},
        )

    def _validate_forcing(
        self, x: xr.DataArray, forcing: xr.DataArray, continuation: bool = False
    ) -> None:
        expected = self.forcing_coords()
        if continuation:
            expected = expected.isel(lead_time=slice(-1, None))
        expected = coord_array_like(
            expected,
            {"lead_time": x.lead_time.values[-1:] + expected.lead_time.values},
        )
        handshake_dataarray(forcing, expected)
        if forcing.dims != x.dims:
            raise ValueError("Forcing dimensions must match the state dimensions")
        for dimension in x.dims[: x.get_axis_num("lead_time")]:
            handshake_size(forcing, dimension, x.sizes[dimension])
            if dimension in x.coords:
                handshake_coords(forcing, x, dimension)

    def default_sources(self) -> tuple[DataSource, DataSource]:
        """Recommend ACE2 ERA5 initial conditions and forcing sources.

        Returns
        -------
        tuple[DataSource, DataSource]
            Initial-condition source followed by the forcing source, which provides
            all forcing variables described in the ACE2-ERA5 paper.
        """
        return (
            ACE2ERA5Data(mode="initial_conditions"),
            ACE2ERA5Data(mode="forcing"),
        )

    def __call__(self, x: xr.DataArray, forcing: xr.DataArray) -> xr.DataArray:
        """Compute the first forecast using caller-provided forcing, without hooks.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching ``input_coords()``.
        forcing : xr.DataArray
            Complete initial window matching ``forcing_coords()``.

        Returns
        -------
        xr.DataArray
            First forecast matching ``output_coords(x)``.
        """
        return self.initialize(x, forcing)[0]

    def initialize(
        self, x: xr.DataArray, forcing: xr.DataArray
    ) -> tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray]]:
        """Predict and retain only missing prognostics and the forcing boundary.

        Parameters
        ----------
        x : xr.DataArray
            Initial prognostic fields matching ``input_coords()``.
        forcing : xr.DataArray
            Full forcing window matching ``forcing_coords()`` at the input and
            forecast times. The caller supplies these fields on the model grid.

        Returns
        -------
        tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray]]
            First forecast and state containing unpublished input fields and the
            final forcing frame. Iterator hooks are not applied.
        """
        handshake_nonempty(x)
        y = self._predict(x, forcing)
        missing = [
            name
            for name in self._prog_vars_e2s
            if name not in self._all_out_variables_e2s
        ]
        return y, (
            x.sel(variable=missing).copy(deep=True),
            forcing.isel(lead_time=slice(-1, None)).copy(deep=True),
        )

    def step(
        self,
        y: xr.DataArray,
        forcing: xr.DataArray,
        state: tuple[xr.DataArray, xr.DataArray],
    ) -> tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray]]:
        """Advance from the forecast, new forcing, and missing-field state.

        Parameters
        ----------
        y : xr.DataArray
            Previous forecast, including any caller-applied edits.
        forcing : xr.DataArray
            New forcing frame at the next forecast time; the preceding frame is
            retained in ``state``.
        state : tuple[xr.DataArray, xr.DataArray]
            Missing prognostic fields and forcing boundary from ``initialize``
            or ``step``.

        Returns
        -------
        tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray]]
            Next forecast and updated state, without iterator hooks.
        """
        missing, previous_forcing = state
        self._validate_forcing(y, forcing, continuation=True)
        forcing = xr.concat(
            [previous_forcing, forcing],
            dim="lead_time",
            coords="minimal",
            compat="override",
            join="exact",
        )
        missing = missing.assign_coords(lead_time=y.lead_time.values)
        present = y.sel(
            variable=[
                name
                for name in self._prog_vars_e2s
                if name in self._all_out_variables_e2s
            ]
        )
        x = xr.concat(
            [present, missing],
            dim="variable",
            coords="minimal",
            compat="override",
            join="exact",
        ).sel(variable=self._prog_vars_e2s)
        x.attrs, x.encoding = deepcopy(y.attrs), deepcopy(y.encoding)
        return self.initialize(x, forcing)

    def create_iterator(
        self, x: xr.DataArray, forcing: xr.DataArray
    ) -> Generator[xr.DataArray, xr.DataArray | tuple[xr.DataArray, ...] | None, None]:
        """Creates an iterator to perform time-integration of ACE2ERA5.

        Yields forecasts only. Send the next forcing frame to advance.

        Parameters
        ----------
        x : xr.DataArray
            Initial prognostic state.
        forcing : xr.DataArray
            Initial forcing window on the declared grid.

        Yields
        ------
        xr.DataArray
            Forecasts at successive lead times.
        """
        yield from self._default_create_iterator(x, forcing)


class StochasticACE2Base(ACE2ERA5):
    """Stochastic ACE2-family prognostic base built on :class:`ACE2ERA5`.

    Subclasses supply the stepper and packaged weights. This base keeps the
    noise position of one rollout in the state returned by :meth:`initialize`
    and :meth:`step`: the missing prognostic fields, the last forcing frame, the
    rollout seed and the step index. Call :meth:`set_rng` before a new rollout.
    Continuing an existing ``(y, state)`` pair ignores later :meth:`set_rng`
    calls.

    Parameters
    ----------
    stepper : Stepper
        Loaded ``fme.ace.stepper.single_module.Stepper``.
    dt : numpy.timedelta64, optional
        Lead-time increment, by default 6 hours.
    """

    stochastic: bool = True
    _rng: torch.Generator | None = None

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Seed the stream used to start new rollouts.

        Parameters
        ----------
        seed : int
            Seed for rollouts created after this call.
        reset : bool, optional
            When True, replace any existing stream. When False, seed only if
            no stream exists yet, by default True.
        """
        if reset or self._rng is None:
            self._rng = torch.Generator()
            self._rng.manual_seed(int(seed))

    def _next_rollout_seed(self) -> int:
        if self._rng is None:
            return int(torch.randint(0, 2**31 - 1, (1,)).item())
        return int(torch.randint(0, 2**31 - 1, (1,), generator=self._rng).item())

    def _predict(
        self, x: xr.DataArray, forcing: xr.DataArray, seed: int | None = None
    ) -> xr.DataArray:
        step_seed = self._next_rollout_seed() if seed is None else int(seed)
        with _fork_global_rng(step_seed):
            return super()._predict(x, forcing)

    def _retain_missing(self, x: xr.DataArray) -> xr.DataArray:
        missing = [
            name
            for name in self._prog_vars_e2s
            if name not in self._all_out_variables_e2s
        ]
        if not missing:
            retained = x.isel(variable=slice(0, 0))
        else:
            retained = x.sel(variable=missing)
        return retained.copy(deep=True)

    # The state widens ACE2ERA5's (missing, forcing) pair with the rollout seed and
    # step index, which is why the override signature differs.
    def initialize(  # type: ignore[override]
        self, x: xr.DataArray, forcing: xr.DataArray
    ) -> tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray, int, int]]:
        """Predict the first 6-hour state and keep the rollout noise seed.

        Parameters
        ----------
        x : xr.DataArray
            Initial prognostic fields matching ``input_coords()``.
        forcing : xr.DataArray
            Forcing window matching ``forcing_coords()`` at the input time and
            the first forecast time.

        Returns
        -------
        tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray, int, int]]
            First forecast, then state ``(missing prognostics, last forcing
            frame, rollout seed, step index)``. The step index is 0 for this
            forecast. Iterator hooks are not applied.
        """
        handshake_nonempty(x)
        rollout_seed = self._next_rollout_seed()
        y = self._predict(x, forcing, _indexed_seed(rollout_seed, 0))
        return y, (
            self._retain_missing(x),
            forcing.isel(lead_time=slice(-1, None)).copy(deep=True),
            int(rollout_seed),
            0,
        )

    def step(  # type: ignore[override]
        self,
        y: xr.DataArray,
        forcing: xr.DataArray,
        state: tuple[xr.DataArray, xr.DataArray, int, int],
    ) -> tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray, int, int]]:
        """Advance one 6-hour step from the previous forecast and its state.

        Parameters
        ----------
        y : xr.DataArray
            Previous forecast, including any caller-applied edits.
        forcing : xr.DataArray
            Forcing frame at the next forecast time. The frame before it is
            the second entry of ``state``.
        state : tuple[xr.DataArray, xr.DataArray, int, int]
            Missing prognostic fields, previous forcing frame, rollout seed
            and the step index of ``y``.

        Returns
        -------
        tuple[xr.DataArray, tuple[xr.DataArray, xr.DataArray, int, int]]
            Next forecast and updated state. ``y`` and ``state`` are not
            modified, and iterator hooks are not applied.
        """
        missing, previous_forcing, rollout_seed, step_index = state
        self._validate_forcing(y, forcing, continuation=True)
        window = xr.concat(
            [previous_forcing, forcing],
            dim="lead_time",
            coords="minimal",
            compat="override",
            join="exact",
        )
        present_names = [
            name for name in self._prog_vars_e2s if name in self._all_out_variables_e2s
        ]
        present = y.sel(variable=present_names)
        if missing.sizes.get("variable", 0) == 0:
            x = present
        else:
            carried = missing.assign_coords(lead_time=y.lead_time.values)
            x = xr.concat(
                [present, carried],
                dim="variable",
                coords="minimal",
                compat="override",
                join="exact",
            )
        x = x.sel(variable=self._prog_vars_e2s)
        x.attrs, x.encoding = deepcopy(y.attrs), deepcopy(y.encoding)
        y_next = self._predict(
            x, window, _indexed_seed(int(rollout_seed), step_index + 1)
        )
        return y_next, (
            self._retain_missing(x),
            window.isel(lead_time=slice(-1, None)).copy(deep=True),
            int(rollout_seed),
            int(step_index) + 1,
        )


class ACE2p5ERA5Base(StochasticACE2Base):
    """Shared base for the ACE2.5-ERA5 checkpoints.

    Subclasses set the checkpoint file, reference store, grid and default time
    step. Do not call this class directly.

    Parameters
    ----------
    stepper : Stepper
        Loaded ``fme.ace.stepper.single_module.Stepper``.
    dt : numpy.timedelta64, optional
        Lead-time increment. By default the subclass time step.
    """

    _CHECKPOINT_FILE: str = ""
    _STORE: Literal["1deg-daily", "1deg-6hourly", "4deg-daily"] = "1deg-daily"
    _GRID: str = "gaussian-f90"
    _DEFAULT_DT: np.timedelta64 = np.timedelta64(24, "h")

    def __init__(self, stepper: Any, dt: np.timedelta64 | None = None) -> None:
        super().__init__(stepper=stepper, dt=self._DEFAULT_DT if dt is None else dt)

    def default_sources(self) -> tuple[DataSource, DataSource]:
        """Recommend ACE2.5-ERA5 reference data for initial conditions and forcing.

        Returns
        -------
        tuple[DataSource, DataSource]
            Initial-condition source followed by the forcing source. Both read the
            reference store matching this checkpoint.
        """
        return (
            ACE2p5ERA5Data(store=self._STORE),
            ACE2p5ERA5Data(store=self._STORE),
        )

    @classmethod
    def load_default_package(cls) -> Package:
        """Load the default ACE2.5-ERA5 package from Hugging Face.

        Returns
        -------
        Package
            Hugging Face package ``allenai/ACE2.5-ERA5``.
        """
        return Package(
            "hf://allenai/ACE2.5-ERA5",
            cache_options={
                "cache_storage": Package.default_cache("ace2p5_era5"),
                "same_names": True,
            },
        )

    @classmethod
    @check_optional_dependencies()
    def load_model(
        cls,
        package: Package,
        dt: np.timedelta64 | None = None,
    ) -> PrognosticModel:
        """Load an ACE2.5-ERA5 checkpoint from a package.

        Parameters
        ----------
        package : Package
            Package that contains the checkpoint file of this class.
        dt : numpy.timedelta64, optional
            Lead-time increment. By default the time step of this checkpoint.

        Returns
        -------
        PrognosticModel
            Loaded ACE2.5-ERA5 prognostic model.
        """
        checkpoint_path = package.resolve(cls._CHECKPOINT_FILE)
        stepper = load_stepper(checkpoint_path)
        return cls(stepper=stepper, dt=dt)


@check_optional_dependencies()
class ACE2p5ERA5(ACE2p5ERA5Base):
    """ACE2.5-ERA5 stochastic climate emulator, 1-degree daily checkpoint.

    The primary ACE2.5-ERA5 model: 46M parameters at 1-degree resolution with a
    daily time step. It is trained on ERA5 and produces calibrated ensemble
    members. The wrapper keeps the noise position of each rollout in its state,
    so call :meth:`set_rng` before a new rollout.

    Parameters
    ----------
    stepper : Stepper
        Loaded ``fme.ace.stepper.single_module.Stepper``.
    dt : numpy.timedelta64, optional
        Lead-time increment, by default 24 hours.

    References
    ----------
    - ACE2.5-ERA5 model: https://huggingface.co/allenai/ACE2.5-ERA5
    - ACE code: https://github.com/ai2cm/ace

    Warning
    -------
    Use input data on the same CUDA device the package was loaded on.
    ``torch.cuda.current_device()`` at load time is the device fme keeps.

    Badges
    ------
    region:global class:climate product:wind product:precip product:temp product:atmos
    year:2026 provider:ai2 backend:pytorch
    """

    _CHECKPOINT_FILE = "ace2.5-era5.tar"
    _STORE = "1deg-daily"
    _GRID = "gaussian-f90"
    _DEFAULT_DT = np.timedelta64(24, "h")


@check_optional_dependencies()
class ACE2p5ERA5_6H(ACE2p5ERA5Base):
    """ACE2.5-ERA5 stochastic climate emulator, 1-degree 6-hourly checkpoint.

    Same architecture as :class:`ACE2p5ERA5` with a 6-hour time step. Released
    for competitive short-range weather skill with calibrated spread. The
    wrapper keeps the noise position of each rollout in its state, so call
    :meth:`set_rng` before a new rollout.

    Parameters
    ----------
    stepper : Stepper
        Loaded ``fme.ace.stepper.single_module.Stepper``.
    dt : numpy.timedelta64, optional
        Lead-time increment, by default 6 hours.

    References
    ----------
    - ACE2.5-ERA5 model: https://huggingface.co/allenai/ACE2.5-ERA5
    - ACE code: https://github.com/ai2cm/ace

    Warning
    -------
    Use input data on the same CUDA device the package was loaded on.
    ``torch.cuda.current_device()`` at load time is the device fme keeps.

    Badges
    ------
    region:global class:climate product:wind product:precip product:temp product:atmos
    year:2026 provider:ai2 backend:pytorch
    """

    _CHECKPOINT_FILE = "ace2.5-era5-6h.tar"
    _STORE = "1deg-6hourly"
    _GRID = "gaussian-f90"
    _DEFAULT_DT = np.timedelta64(6, "h")


@check_optional_dependencies()
class ACE2p5ERA5_4Deg(ACE2p5ERA5Base):
    """ACE2.5-ERA5 stochastic climate emulator, 4-degree daily checkpoint.

    The coarse ACE2.5-ERA5 model: 14M parameters on a 45 by 90 Gaussian grid with
    a daily time step. It is a lower-cost option with comparable climate skill at
    this resolution. The wrapper keeps the noise position of each rollout in its
    state, so call :meth:`set_rng` before a new rollout.

    Parameters
    ----------
    stepper : Stepper
        Loaded ``fme.ace.stepper.single_module.Stepper``.
    dt : numpy.timedelta64, optional
        Lead-time increment, by default 24 hours.

    References
    ----------
    - ACE2.5-ERA5 model: https://huggingface.co/allenai/ACE2.5-ERA5
    - ACE code: https://github.com/ai2cm/ace

    Warning
    -------
    Use input data on the same CUDA device the package was loaded on.
    ``torch.cuda.current_device()`` at load time is the device fme keeps.

    Badges
    ------
    region:global class:climate product:wind product:precip product:temp product:atmos
    year:2026 provider:ai2 backend:pytorch
    """

    _CHECKPOINT_FILE = "ace2.5-era5-4deg.tar"
    _STORE = "4deg-daily"
    _GRID = "gaussian-4deg"
    _DEFAULT_DT = np.timedelta64(24, "h")


@check_optional_dependencies()
class ACE2SXSHiELD(StochasticACE2Base):
    """ACE2S-X-SHiELD stochastic climate emulator.

    ACE2S-X-SHiELD is a stochastic Ai2 Climate Emulator trained to reproduce a
    1-degree coarsening of GFDL's X-SHiELD simulation. It steps the global
    atmosphere every 6 hours. Precipitation rate, 10 m winds and sea-level
    pressure from this rollout are the coarse inputs of :class:`HiROv2`.

    The wrapper keeps the noise position of one rollout in the state returned
    by :meth:`initialize` and :meth:`step`. It does not write an Earth2Studio
    checkpoint catalog. Call :meth:`set_rng` before a new rollout. Continuing
    an existing ``(y, state)`` pair ignores later :meth:`set_rng` calls.

    Parameters
    ----------
    stepper : Stepper
        Loaded ``fme.ace.stepper.single_module.Stepper``.
    dt : numpy.timedelta64, optional
        Lead-time increment, by default 6 hours.

    References
    ----------
    - HiRO-ACEv2: https://arxiv.org/abs/2610.17693
    - ACE code: https://github.com/ai2cm/ace
    - Hugging Face: https://huggingface.co/allenai/HiRO-ACEv2

    Warning
    -------
    Use input data on the same CUDA device the package was loaded on.
    ``torch.cuda.current_device()`` at load time is the device fme keeps.

    Badges
    ------
    region:global class:climate product:wind product:precip product:temp product:atmos
    year:2026 provider:ai2 backend:pytorch
    """

    _CHECKPOINT_FILE = "ACE2S-X-SHiELD.ckpt"

    def __init__(
        self,
        stepper: Any,
        dt: np.timedelta64 = np.timedelta64(6, "h"),
    ) -> None:
        super().__init__(stepper=stepper, dt=dt)

    def default_sources(self) -> tuple[DataSource, DataSource]:
        """Recommend X-SHiELD initial conditions and forcing.

        Returns
        -------
        tuple[DataSource, DataSource]
            ``ACE2SXSHiELDData`` in initial-condition mode, then forcing mode.
            Both read ``allenai/HiRO-ACEv2``.
        """
        return (
            ACE2SXSHiELDData(mode="initial_conditions"),
            ACE2SXSHiELDData(mode="forcing"),
        )

    @classmethod
    def load_default_package(cls) -> Package:
        """Load the HiRO-ACEv2 package that contains the ACE2S checkpoint.

        Returns
        -------
        Package
            Hugging Face package ``allenai/HiRO-ACEv2``.
        """
        return Package(
            "hf://allenai/HiRO-ACEv2",
            cache_options={
                "cache_storage": Package.default_cache("hiro_acev2"),
                "same_names": True,
            },
        )

    @classmethod
    @check_optional_dependencies()
    def load_model(
        cls,
        package: Package,
        dt: np.timedelta64 = np.timedelta64(6, "h"),
    ) -> PrognosticModel:
        """Load ACE2S-X-SHiELD from a package.

        Parameters
        ----------
        package : Package
            Package that contains ``ACE2S-X-SHiELD.ckpt``.
        dt : numpy.timedelta64, optional
            Lead-time increment, by default 6 hours.

        Returns
        -------
        PrognosticModel
            Loaded ACE2S-X-SHiELD wrapper.
        """
        checkpoint_path = package.resolve(cls._CHECKPOINT_FILE)
        stepper = load_stepper(checkpoint_path)
        return cls(stepper=stepper, dt=dt)
