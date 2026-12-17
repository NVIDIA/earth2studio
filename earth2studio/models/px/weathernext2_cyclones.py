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

import copy
import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data.base import DataSource
from earth2studio.lexicon.wb2 import WB2Lexicon
from earth2studio.models.auto import AutoModelMixin, Package
from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.graphcast_operational import (
    _jax_initialize,
    _jax_output_coords,
    _jax_signature,
    _jax_step,
)
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.utils.coords import handshake_size, handshake_time
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import CoordinateSystem

try:
    import chex
    import haiku as hk
    import jax
    import pandas as pd
    from weathernext.cyclones import constants as cyclone_constants
    from weathernext.cyclones import direct_tracker_6h_v1_config
    from weathernext.utils import checkpoint, data_utils, fiddle_config_io
    from weathernext.weathernext2 import fgn
except ImportError:
    OptionalDependencyFailure("weathernext")
    chex = None
    checkpoint = None
    data_utils = None
    cyclone_constants = None
    direct_tracker_6h_v1_config = None
    fgn = None
    fiddle_config_io = None
    hk = None
    jax = None
    pd = None


SURFACE_INPUT_VARIABLES = [
    "t2m",
    "msl",
    "v10m",
    "u10m",
    "sst",
]
SURFACE_OUTPUT_VARIABLES = SURFACE_INPUT_VARIABLES + ["tp06"]
ATMOS_VARIABLES = ["t", "z", "u", "v", "w", "q"]
PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LEVEL_VARIABLES = [
    f"{var}{level}" for var in ATMOS_VARIABLES for level in PRESSURE_LEVELS
]

INPUT_VARIABLES = SURFACE_INPUT_VARIABLES + LEVEL_VARIABLES
OUTPUT_VARIABLES = SURFACE_OUTPUT_VARIABLES + LEVEL_VARIABLES


def _target_variables(variables: list[str]) -> tuple[str, ...]:
    """WeatherNext target names of Earth2Studio variables, in first-seen order."""
    return tuple(
        dict.fromkeys(WB2Lexicon.VOCAB[var].split("::")[0] for var in variables)
    )


WN2_TARGET_VARIABLES = _target_variables(OUTPUT_VARIABLES)
INV_VOCAB = {v: k for k, v in WB2Lexicon.VOCAB.items()}
KNOTS_TO_METERS_PER_SECOND = 0.514444


def _add_e2s_cyclone_columns(tracks: "pd.DataFrame") -> "pd.DataFrame":
    """Add Earth2Studio TC observation aliases to WeatherNext track columns."""
    if tracks.empty:
        return tracks
    tracks = tracks.copy()
    tracks["tcmsl"] = tracks["minimum_sea_level_pressure_hpa"] * 100.0
    tracks["tcw10m"] = (
        tracks["maximum_sustained_wind_speed_knots"] * KNOTS_TO_METERS_PER_SECOND
    )
    return tracks


class _WeatherNext2Base(torch.nn.Module, AutoModelMixin, PrognosticMixin):
    """Shared implementation for WeatherNext 2 model variants."""

    MODEL_NAME: str
    stochastic = True
    PARAMS_PATH: str
    SAMPLE_PATH: str
    INPUT_VARIABLES: list[str] = INPUT_VARIABLES
    OUTPUT_VARIABLES: list[str] = OUTPUT_VARIABLES
    TARGET_VARIABLES: tuple[str, ...] = WN2_TARGET_VARIABLES
    # Cyclone fields of every predicted step. Steps are added by building a new
    # tuple, so iterator states share one without copying it.
    _cyclone_fields: tuple[xr.Dataset, ...]
    # The fields the tracker last ran on, and the tracks it found in them
    _cyclone_tracks_cache: "tuple[tuple[xr.Dataset, ...], pd.DataFrame] | None"

    def __init__(
        self,
        ckpt: "fgn.CheckPoint",
        land_sea_mask: np.ndarray,
        geopotential_at_surface: np.ndarray,
        jit_compile: bool = True,
        track_cyclones: bool = False,
    ):
        super().__init__()

        self.ckpt = ckpt
        self.land_sea_mask = land_sea_mask
        self.geopotential_at_surface = geopotential_at_surface
        self.prng_key = None
        self.track_cyclones = track_cyclones
        self._cyclone_tracker: Callable[..., "pd.DataFrame"] | None = None
        self._reset_cyclone_tracks()
        if self.track_cyclones:
            tracker_config = direct_tracker_6h_v1_config.get_config()
            self._cyclone_tracker = tracker_config.tracker_constructor(
                **tracker_config.tracker_kwargs
            )
        self.task_config = self._load_task_config()
        self.run_forward = self._load_run_forward_from_checkpoint(
            jit_compile=jit_compile
        )

        self.register_buffer("device_buffer", torch.empty(0))

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Set the JAX random number generator.

        Parameters
        ----------
        seed : int
            Seed for the random number generator.
        reset : bool, optional
            Reset the generator state from ``seed``, by default True.
        """
        if reset or self.prng_key is None:
            self.prng_key = jax.random.PRNGKey(seed)

    def _next_rng(self, time_index: int) -> "chex.PRNGKey":
        if self.prng_key is None:
            return jax.random.PRNGKey(np.random.randint(0, 2**31))
        self.prng_key, rng = jax.random.split(self.prng_key)
        return rng

    @property
    def cyclone_tracks(self) -> "pd.DataFrame":
        """Tropical cyclone tracks of the latest model run.

        The tracker runs when the tracks are read, on all steps predicted so
        far, and its result is kept until the next step. Reading the tracks
        once after a rollout runs the tracker once per forecast. For multiple
        forecasts, track IDs are prefixed with their input time position.
        """
        if not self.track_cyclones:
            logger.warning("Cyclone tracking is currently not active on this model.")
            return pd.DataFrame()
        fields = self._cyclone_fields
        if self._cyclone_tracks_cache is None or (
            self._cyclone_tracks_cache[0] is not fields
        ):
            self._cyclone_tracks_cache = (fields, self._track_cyclones(fields))
        return self._cyclone_tracks_cache[1].copy()

    def _reset_cyclone_tracks(self) -> None:
        """Forget the cyclone fields and tracks of the previous model run."""
        self._cyclone_fields = ()
        self._cyclone_tracks_cache = None

    def _track_cyclones(self, fields: tuple[xr.Dataset, ...]) -> "pd.DataFrame":
        """Track the cyclones of every forecast in the given steps.

        Parameters
        ----------
        fields : tuple[xr.Dataset, ...]
            Cyclone fields of predicted steps, as ``_record_cyclone_fields``
            stores them

        Returns
        -------
        pd.DataFrame
            Tracks of each forecast, one forecast per input time position, with the
            Earth2Studio column aliases
        """
        if not fields or self._cyclone_tracker is None:
            return pd.DataFrame()
        forecasts: dict[int, list[xr.Dataset]] = {}
        for step in fields:
            forecasts.setdefault(int(step["forecast_index"].item()), []).append(step)
        tracks = []
        for index, steps in forecasts.items():
            table = _add_e2s_cyclone_columns(
                self._cyclone_tracker(
                    xr.concat(steps, dim="time")
                    .sortby("time")
                    .drop_vars("forecast_index"),
                    initial_storms_df=self._empty_initial_storms(),
                )
            )
            if len(forecasts) > 1 and not table.empty:
                table["track_id"] = f"{index}:" + table["track_id"].astype(str)
            tracks.append(table)
        found = [table for table in tracks if not table.empty]
        if not found:
            # No cyclone in any forecast: an empty table that keeps its columns
            return tracks[0]
        return pd.concat(found, ignore_index=True)

    @staticmethod
    def _empty_initial_storms() -> "pd.DataFrame":
        """Create an empty initial storm table for pure cyclogenesis tracking."""
        return pd.DataFrame(
            columns=[
                cyclone_constants.TRACK_ID,
                cyclone_constants.LEAD_TIME,
                cyclone_constants.VALID_TIME,
                cyclone_constants.LAT,
                cyclone_constants.LON,
            ]
        )

    def _record_cyclone_fields(
        self, predictions: xr.Dataset, coords: CoordinateSystem, forecast_index: int
    ) -> None:
        """Store the cyclone fields of a predicted step for ``cyclone_tracks``.

        The tracker does not run here: tracks span steps, so it needs all steps
        of a forecast, and running it after each step would make the cost of a
        rollout grow with the square of its length.

        Parameters
        ----------
        predictions : xr.Dataset
            Native WeatherNext prediction of one step
        coords : CoordinateSystem
            Output coordinates of the step, with its initial and lead time
        forecast_index : int
            Position along the input time axis, distinguishing repeated timestamps
        """
        if not self.track_cyclones:
            return
        if self._cyclone_tracker is None:
            logger.warning("Cyclone tracking is active, but no tracker is available.")
            return

        init_times = np.asarray(coords["time"]).reshape(-1)
        if len(init_times) != 1:
            logger.warning(
                "Cyclone tracking currently supports one init time per model run."
            )
            return

        cyclone_vars = [
            var for var in predictions.data_vars if var.startswith("cyclone")
        ]
        if not cyclone_vars:
            logger.warning(
                "Cyclone tracking is active, but this prediction did not include "
                "cyclone fields."
            )
            return

        cyclone_predictions = predictions[cyclone_vars].copy()
        if "batch" in cyclone_predictions.dims:
            if cyclone_predictions.sizes["batch"] != 1:
                logger.warning("Cyclone tracking currently supports batch size one.")
                return
            cyclone_predictions = cyclone_predictions.isel(batch=0, drop=True)
        cyclone_predictions = cyclone_predictions.assign_coords(
            time=np.asarray(coords["lead_time"]),
            init_time=init_times[0],
            forecast_index=forecast_index,
        )
        for name in cyclone_predictions.data_vars:
            array = cyclone_predictions[name]
            cyclone_predictions[name] = xr.DataArray(
                np.asarray(array.data),
                dims=array.dims,
                coords=array.coords,
                attrs=array.attrs,
                name=name,
            )

        self._cyclone_fields += (cyclone_predictions,)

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
            Allocation-free DataArray input signature for the six-hour
            history on the checkpoint grid.
        """
        return _jax_signature(self.INPUT_VARIABLES, 6, self.land_sea_mask.shape)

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
            forecast, including accumulated precipitation.
        """
        return _jax_output_coords(self, input_coords, self.OUTPUT_VARIABLES, 6)

    @classmethod
    def load_default_package(cls) -> Package:
        """Load default pre-trained WeatherNext 2 package from Google Cloud.

        Returns
        -------
        Package
            Model package.
        """
        return Package(
            "gs://dm_graphcast/weathernext2",
            cache_options={
                "cache_storage": Package.default_cache("weathernext2"),
                "same_names": True,
            },
        )

    @classmethod
    @check_optional_dependencies()
    def load_model(
        cls,
        package: Package,
        jit_compile: bool = True,
        track_cyclones: bool = False,
    ) -> PrognosticModel:
        """Load prognostic model from package.

        Parameters
        ----------
        package : Package
            Package to load model from.
        jit_compile : bool, optional
            JIT-compile the model forward pass, by default True.
        track_cyclones : bool, optional
            Accumulate tropical cyclone tracks in the ``cyclone_tracks`` property,
            by default False.

        Returns
        -------
        PrognosticModel
            Prognostic model.
        """
        params_path = package.resolve(cls.PARAMS_PATH)
        with open(params_path, "rb") as f:
            ckpt = checkpoint.load(f, fgn.CheckPoint)

        sample_input = xr.load_dataset(package.resolve(cls.SAMPLE_PATH))
        land_sea_mask = sample_input["land_sea_mask"].values
        geopotential_at_surface = sample_input["geopotential_at_surface"].values

        return cls(
            ckpt,
            land_sea_mask,
            geopotential_at_surface,
            jit_compile=jit_compile,
            track_cyclones=track_cyclones,
        )

    def _load_task_config(self) -> Any:
        config = fiddle_config_io.get_fiddle_config_by_name(
            f"weathernext2/configs/{self.MODEL_NAME}"
        )
        target_variables = (
            config.task.target_variables
            if self.track_cyclones
            else tuple(
                variable
                for variable in config.task.target_variables
                if variable in self.TARGET_VARIABLES
            )
        )
        return dataclasses.replace(config.task, target_variables=target_variables)

    def _load_run_forward_from_checkpoint(self, jit_compile: bool = True) -> Callable:
        """Build WeatherNext 2 inference function from checkpoint."""
        config = copy.deepcopy(
            fiddle_config_io.get_fiddle_config_by_name(
                f"weathernext2/configs/{self.MODEL_NAME}"
            )
        )
        task_config = self.task_config
        noisy_function_kwargs = config.predictor_kwargs["noisy_function_kwargs"]
        noisy_function_kwargs["per_var_activation_fns"] = {
            key: value
            for key, value in noisy_function_kwargs.get(
                "per_var_activation_fns", {}
            ).items()
            if key in task_config.target_variables
        }
        transformer_kwargs = noisy_function_kwargs["mesh_model_ctor"].keywords[
            "transformer_kwargs"
        ]
        if jax.default_backend() == "gpu":
            transformer_kwargs["attention_type"] = "triblockdiag_mha"

        config_inference = fgn.PredictorConfig(
            task=task_config,
            predictor_constructor=config.predictor_constructor,
            predictor_kwargs=config.predictor_kwargs,
            predictor_wrappers=config.predictor_wrappers[:-1],
        )

        @hk.transform
        def run_forward(
            inputs: xr.Dataset, targets_template: xr.Dataset, forcings: xr.Dataset
        ) -> xr.Dataset:
            predictor = fgn.construct_predictor(config_inference)
            return predictor(
                inputs, targets_template=targets_template, forcings=forcings
            )

        def apply(
            rng: "chex.PRNGKey",
            inputs: xr.Dataset,
            targets_template: xr.Dataset,
            forcings: xr.Dataset,
        ) -> xr.Dataset:
            return run_forward.apply(
                self.ckpt.params, rng, inputs, targets_template, forcings
            )

        if jit_compile:
            return jax.jit(apply)
        return apply

    def iterator_result_to_tensor(self, dataset: xr.Dataset) -> torch.Tensor:
        """Convert an xarray Dataset prediction to an Earth2Studio tensor."""
        dataset = dataset[
            [var for var in dataset.data_vars if var in self.TARGET_VARIABLES]
        ]
        for var in list(dataset.data_vars):
            if "level" in dataset[var].dims:
                for level in dataset[var].level:
                    dataset[f"{var}::{level.values}"] = dataset[var].sel(level=level)
                dataset = dataset.drop_vars(var)
            else:
                dataset = dataset.rename({var: f"{var}::"})

        if "level" in dataset.dims:
            dataset = dataset.drop_dims("level")
        if len(dataset.time) > 1:
            dataset = dataset.rename({"time": "lead_time"})
            dataset = dataset.expand_dims(dim="time")
        else:
            dataset = dataset.expand_dims(dim="lead_time")
        if "sample" in dataset.dims:
            dataset = dataset.isel(sample=0, drop=True)

        dataset = dataset.rename({key: INV_VOCAB[key] for key in dataset.data_vars})
        if "batch" in dataset.dims:
            dataarray = (
                dataset[self.OUTPUT_VARIABLES]
                .to_dataarray()
                .T.transpose(
                    ..., "batch", "time", "lead_time", "variable", "lat", "lon"
                )
            )
        else:
            dataarray = (
                dataset[self.OUTPUT_VARIABLES]
                .to_dataarray()
                .T.transpose(..., "time", "lead_time", "variable", "lat", "lon")
            )
        out = torch.from_numpy(dataarray.to_numpy().copy())
        return out.flip(-2)

    @staticmethod
    def get_jax_device_from_tensor(x: torch.Tensor) -> "jax.Device":
        """From a tensor, get device and corresponding JAX device."""
        device_id = x.get_device()
        if device_id == -1:
            return jax.devices("cpu")[0]
        return jax.devices("gpu")[device_id]

    def from_dataarray_to_dataset(
        self, data: xr.DataArray, lead_time: int = 6, hour_steps: int = 6
    ) -> tuple[xr.Dataset, list[str]]:
        """Convert an Earth2Studio DataArray to a WeatherNext 2 Dataset."""
        handshake_time(data)
        handshake_size(data, "time", 1)
        if "lead_time" in data.dims:
            data["lead_time"] = [
                data.time.values[0] + level for level in data.lead_time.values
            ]
            data = data.isel(time=0).reset_coords("time", drop=True)
            data = data.rename({"lead_time": "time"})

        lead_times = range(hour_steps, lead_time + hour_steps, hour_steps)
        target_lead_times = [f"{h}h" for h in lead_times]
        time_deltas = np.concatenate(
            (
                self.input_coords().lead_time.values,
                [np.timedelta64(h, "h") for h in lead_times],
            )
        )
        start_date = data.time.values[-1]
        all_datetimes = [start_date + time_delta for time_delta in time_deltas]

        data = data.to_dataset(dim="variable")
        data = data.rename({key: WB2Lexicon.VOCAB[key] for key in data.data_vars})
        out_data = xr.Dataset(
            coords={
                "time": all_datetimes[0:2],
                "lat": data.lat,
                "lon": data.lon,
                "level": PRESSURE_LEVELS,
            }
        )

        pressure_level_vars: dict[str, list[xr.DataArray]] = {}
        for var in data.data_vars:
            wb2_variable, level = var.split("::")
            if level:
                pressure_level_vars.setdefault(wb2_variable, []).append(
                    data[var].expand_dims(dim=dict(level=[int(level)]))
                )
            else:
                out_data[wb2_variable] = data[var]
        for var in pressure_level_vars:
            out_data[var] = xr.concat(pressure_level_vars[var], dim="level")

        out_data = out_data.assign_coords(
            datetime=all_datetimes[: len(out_data.time.values)]
        )
        out_data = out_data.assign_coords(time=time_deltas[: len(out_data.time.values)])
        # Width comes from the data: the data variables are already carried at
        # the caller's batch size, so pinning the coord to 1 conflicts with them.
        n_batch = int(data.sizes.get("batch", 1))
        out_data["datetime"] = out_data.datetime.expand_dims(dict(batch=n_batch))
        for var in out_data.data_vars:
            if "batch" not in out_data[var].dims:
                out_data[var] = out_data[var].expand_dims(dict(batch=n_batch))

        out_data = out_data.pad(pad_width=dict(time=(0, len(lead_times))))
        out_data = out_data.assign_coords(
            coords=dict(
                time=time_deltas,
                datetime=(("batch", "time"), [all_datetimes] * n_batch),
            )
        )
        out_data = out_data.reindex(lat=sorted(out_data.lat.values))
        out_data = out_data.transpose("batch", "time", "level", "lat", "lon", ...)
        out_data["land_sea_mask"] = xr.DataArray(
            self.land_sea_mask, dims=("lat", "lon")
        )
        out_data["geopotential_at_surface"] = xr.DataArray(
            self.geopotential_at_surface, dims=("lat", "lon")
        )
        out_data["total_precipitation_6hr"] = xr.full_like(
            out_data["2m_temperature"], np.nan
        )
        for var in self.task_config.target_variables:
            if var.startswith("cyclone") and var not in out_data:
                out_data[var] = xr.full_like(out_data["2m_temperature"], np.nan)
        for var in out_data.data_vars:
            out_data[var] = out_data[var].astype(np.float32)
        return out_data, target_lead_times

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Predict six hours ahead and store its cyclone fields, without hooks.

        Parameters
        ----------
        x : xr.DataArray
            Initial history matching ``input_coords()``.

        Returns
        -------
        xr.DataArray
            First forecast matching ``output_coords(x)``. Use ``initialize``
            to retain tracking and random-stream state for continuation.
        """
        return self.initialize(x)[0]

    def initialize(self, x: xr.DataArray) -> tuple[xr.DataArray, dict]:
        """Predict the first forecast and retain history, PRNG keys, and tracks.

        Parameters
        ----------
        x : xr.DataArray
            Initial history matching ``input_coords()``.

        Returns
        -------
        tuple[xr.DataArray, dict]
            First six-hour forecast and preceding history, per-time PRNG keys and
            cyclone tracking state. Iterator hooks are not applied.
        """
        return _jax_initialize(self, x, 6, jax, data_utils)

    def step(self, y: xr.DataArray, state: dict) -> tuple[xr.DataArray, dict]:
        """Advance the forecast from explicit history, PRNG keys, and tracks.

        Parameters
        ----------
        y : xr.DataArray
            Previous forecast, including any caller-applied edits.
        state : dict
            History, PRNG keys and cyclone fields from ``initialize`` or ``step``.

        Returns
        -------
        tuple[xr.DataArray, dict]
            Next six-hour forecast and updated state, without iterator hooks.
        """
        return _jax_step(self, y, state, 6, jax, data_utils)

    def create_iterator(self, x: xr.DataArray) -> Iterator[xr.DataArray]:
        """Yield six-hour forecasts, starting with initialization's prediction.

        Parameters
        ----------
        x : xr.DataArray
            Initial history matching ``input_coords()``.

        Yields
        ------
        xr.DataArray
            Forecasts after the rear hook. The front hook runs before subsequent
            steps; both hooks feed recurrence directly.
        """
        yield from self._default_create_iterator(x)


@check_optional_dependencies()
class WeatherNext2CyclonesMini(_WeatherNext2Base):
    """WeatherNext 2 Cyclones Mini medium-range forecast model.

    WeatherNext 2 is Google DeepMind's global medium-range weather forecasting
    model family. This wrapper uses the public ``WeatherNextCyclones_Mini``
    checkpoint and 1 degree sample grid.

    The model requires two input states, valid at ``-6h`` and ``0h`` lead time,
    and predicts 6 hours forward per model call. By default this wrapper returns
    only the gridded weather fields expected by Earth2Studio prognostic models.
    Cyclone tracking can be enabled with ``track_cyclones=True`` to accumulate
    WeatherNext's tropical cyclone track diagnostics in the ``cyclone_tracks``
    property without changing the model output type.

    Note
    ----
    For more information see the following references:

    - https://doi.org/10.1038/s41586-026-10953-2
    - https://github.com/google-deepmind/weathernext
    - https://huggingface.co/kashif/weathernext2

    Warning
    -------
    The cyclone-tracking interface, including ``track_cyclones`` and
    ``cyclone_tracks``, is in beta and may change in future releases as
    Earth2Studio standardizes how track diagnostics are exposed.

    We encourage users to familiarize themselves with the license restrictions of this
    model's checkpoints.

    Parameters
    ----------
    ckpt : fgn.CheckPoint
        Model checkpoint containing weights.
    land_sea_mask : np.ndarray
        Land-sea mask on the WeatherNext grid.
    geopotential_at_surface : np.ndarray
        Surface geopotential on the WeatherNext grid.
    jit_compile : bool, optional
        JIT-compile the model forward pass, by default True.
    track_cyclones : bool, optional
        Accumulate tropical cyclone tracks in the ``cyclone_tracks`` property,
        by default False.

    Examples
    --------
    Access tropical cyclone tracks after a model call:

    >>> model = WeatherNext2CyclonesMini.load_model(
    ...     WeatherNext2CyclonesMini.load_default_package(),
    ...     track_cyclones=True,
    ... )
    >>> x = model(x)
    >>> tracks = model.cyclone_tracks
    >>> tracks[["track_id", "lead_time", "lat", "lon", "tcmsl", "tcw10m"]]

    The ``tcmsl`` and ``tcw10m`` columns provide Earth2Studio-compatible names
    for the minimum sea-level pressure and surface wind speed diagnostics.

    The tracker filters short-lived cyclogenesis tracks, so short rollouts can
    return an empty dataframe even when cyclone tracking is active. The active
    duration threshold is set by
    `model._cyclone_tracker.cyclogenesis_minimum_duration`.

    Badges
    ------
    region:global class:medium-range product:wind product:precip product:temp product:atmos
    product:ocean year:2026 gpu:40gb provider:google backend:jax
    """

    MODEL_NAME = "WeatherNextCyclones_Mini"
    PARAMS_PATH = "params/WeatherNextCyclones_Mini_<2024.npz"
    SAMPLE_PATH = (
        "dataset/source-hres_forecast_init-2024-10-07 00:00:00_"
        "res-1.0_levels-13_steps-01.nc"
    )


@check_optional_dependencies()
class WeatherNext2Cyclones(_WeatherNext2Base):
    """WeatherNext 2 Cyclones operational medium-range forecast model.

    This wrapper uses Google DeepMind's operational 0.25 degree
    ``WeatherNextCyclones_<2025`` checkpoint family. These are the models that
    ran during the 2025 Atlantic hurricane season. Four trained checkpoint
    members are available; ``load_model`` selects member 1 by default.

    The model requires two input states, valid at ``-6h`` and ``0h`` lead time,
    and predicts 6 hours forward per model call. Cyclone tracking can be enabled
    with ``track_cyclones=True`` to accumulate WeatherNext's tropical cyclone
    diagnostics in the ``cyclone_tracks`` property.

    Note
    ----
    To avoid JAX preallocating GPU memory and use the CUDA virtual memory
    management allocator, set these variables before importing JAX or
    Earth2Studio:

    .. code-block:: console

        export XLA_PYTHON_CLIENT_PREALLOCATE=false
        export XLA_PYTHON_CLIENT_ALLOCATOR=vmm

    Note
    ----
    For more information see the following references:

    - https://doi.org/10.1038/s41586-026-10953-2
    - https://github.com/google-deepmind/weathernext#provided-pretrained-models
    - https://huggingface.co/kashif/weathernext2
    - https://docs.jax.dev/en/latest/gpu_memory_allocation.html

    Warning
    -------
    The cyclone-tracking interface, including ``track_cyclones`` and
    ``cyclone_tracks``, is in beta and may change in future releases as
    Earth2Studio standardizes how track diagnostics are exposed.

    We encourage users to familiarize themselves with the license restrictions of this
    model's checkpoints.

    Parameters
    ----------
    ckpt : fgn.CheckPoint
        Model checkpoint containing weights.
    land_sea_mask : np.ndarray
        Land-sea mask on the WeatherNext grid.
    geopotential_at_surface : np.ndarray
        Surface geopotential on the WeatherNext grid.
    jit_compile : bool, optional
        JIT-compile the model forward pass, by default True.
    track_cyclones : bool, optional
        Accumulate tropical cyclone tracks in the ``cyclone_tracks`` property,
        by default False.

    Examples
    --------
    Access tropical cyclone tracks after a model call:

    >>> model = WeatherNext2Cyclones.load_model(
    ...     WeatherNext2Cyclones.load_default_package(),
    ...     track_cyclones=True,
    ... )
    >>> x = model(x)
    >>> tracks = model.cyclone_tracks
    >>> tracks[["track_id", "lead_time", "lat", "lon", "tcmsl", "tcw10m"]]

    The ``tcmsl`` and ``tcw10m`` columns provide Earth2Studio-compatible names
    for the minimum sea-level pressure and surface wind speed diagnostics.

    The tracker filters short-lived cyclogenesis tracks, so short rollouts can
    return an empty dataframe even when cyclone tracking is active. The active
    duration threshold is set by
    `model._cyclone_tracker.cyclogenesis_minimum_duration`.

    Badges
    ------
    region:global class:medium-range product:wind product:precip product:temp product:atmos
    product:ocean year:2026 gpu:80gb provider:google backend:jax
    """

    MODEL_NAME = "WeatherNextCyclones"
    PARAMS_PATH = "params/WeatherNextCyclones_<2025_model{checkpoint_member}.npz"
    SAMPLE_PATH = (
        "dataset/source-hres_forecast_init-2024-10-07 00:00:00_"
        "res-0.25_levels-13_steps-01.nc"
    )

    @classmethod
    def _params_path(cls, checkpoint_member: int) -> str:
        if checkpoint_member not in range(1, 5):
            raise ValueError("checkpoint_member must be an integer from 1 through 4")
        return cls.PARAMS_PATH.format(checkpoint_member=checkpoint_member)

    @classmethod
    @check_optional_dependencies()
    def load_model(
        cls,
        package: Package,
        jit_compile: bool = True,
        track_cyclones: bool = False,
        checkpoint_member: int = 1,
    ) -> PrognosticModel:
        """Load the operational prognostic model from a package.

        Parameters
        ----------
        package : Package
            Package to load model from.
        jit_compile : bool, optional
            JIT-compile the model forward pass, by default True.
        track_cyclones : bool, optional
            Accumulate tropical cyclone tracks in the ``cyclone_tracks`` property,
            by default False.
        checkpoint_member : int, optional
            Operational checkpoint member from 1 through 4, by default 1.

        Returns
        -------
        PrognosticModel
            Prognostic model.
        """
        params_path = package.resolve(cls._params_path(checkpoint_member))
        with open(params_path, "rb") as f:
            ckpt = checkpoint.load(f, fgn.CheckPoint)

        sample_input = xr.load_dataset(package.resolve(cls.SAMPLE_PATH))
        return cls(
            ckpt,
            sample_input["land_sea_mask"].values,
            sample_input["geopotential_at_surface"].values,
            jit_compile=jit_compile,
            track_cyclones=track_cyclones,
        )


@check_optional_dependencies()
class WeatherNext2(WeatherNext2Cyclones):
    """WeatherNext 2 operational medium-range forecast model.

    This wrapper uses Google DeepMind's operational 0.25 degree
    ``WeatherNext2_<2025`` checkpoint family, trained on data through 2024,
    fine-tuned on ECMWF HRES and designed to start from operational HRES initial
    conditions. Four trained checkpoint members are available; ``load_model``
    selects member 1 by default and ``checkpoint_member`` selects another.

    It differs from :class:`WeatherNext2Cyclones` (an independent training run)
    in its weights and in also taking and predicting 100 m wind (``u100m``,
    ``v100m``). Preprocessing, rollout, random number handling and cyclone
    tracking are shared.

    Note
    ----
    For more information see the following references:

    - https://arxiv.org/abs/2506.10772
    - https://github.com/google-deepmind/weathernext#provided-pretrained-models

    Warning
    -------
    The cyclone-tracking interface, including ``track_cyclones`` and
    ``cyclone_tracks``, is in beta and may change in future releases as
    Earth2Studio standardizes how track diagnostics are exposed.

    We encourage users to familiarize themselves with the license restrictions of this
    model's checkpoints.

    Parameters
    ----------
    ckpt : fgn.CheckPoint
        Model checkpoint containing weights.
    land_sea_mask : np.ndarray
        Land-sea mask on the WeatherNext grid.
    geopotential_at_surface : np.ndarray
        Surface geopotential on the WeatherNext grid.
    jit_compile : bool, optional
        JIT-compile the model forward pass, by default True.
    track_cyclones : bool, optional
        Accumulate tropical cyclone tracks in the ``cyclone_tracks`` property,
        by default False.

    Examples
    --------
    Load the second operational checkpoint member:

    >>> model = WeatherNext2.load_model(
    ...     WeatherNext2.load_default_package(), checkpoint_member=2
    ... )
    >>> x = model(x)

    Badges
    ------
    region:global class:medium-range product:wind product:precip product:temp product:atmos
    product:ocean year:2026 gpu:80gb provider:google backend:jax
    """

    MODEL_NAME = "WeatherNext2"
    PARAMS_PATH = "params/WeatherNext2_<2025_model{checkpoint_member}.npz"
    INPUT_VARIABLES = SURFACE_INPUT_VARIABLES + ["u100m", "v100m"] + LEVEL_VARIABLES
    OUTPUT_VARIABLES = (
        SURFACE_INPUT_VARIABLES + ["u100m", "v100m", "tp06"] + LEVEL_VARIABLES
    )
    TARGET_VARIABLES = _target_variables(OUTPUT_VARIABLES)
