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
import functools
from collections.abc import Callable, Iterator
from typing import Any, Literal, get_args

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data.base import DataSource
from earth2studio.grids.base import E2S_CRS, E2S_GRID_ID
from earth2studio.lexicon.wb2 import WB2Lexicon
from earth2studio.models.auto import AutoModelMixin, Package
from earth2studio.models.batch import batch_func
from earth2studio.models.nn.weathernext2_fast import (
    BlockSparseAttention,
    FusedTileAttention,
    KernelProducts,
    batched_points_mesh,
    draw_noise_in_float32,
    use_blocked_points_mesh,
    use_fast_mesh_transformer,
)
from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.graphcast_operational import (
    _jax_forward,
    _jax_initialize,
    _jax_inputs,
    _jax_output_coords,
    _jax_signature,
    _jax_step,
)
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.utils.coords import (
    coord_array_like,
    handshake_size,
    handshake_time,
)
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import CoordinateSystem

try:
    import chex
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import pandas as pd
    import xarray_jax
    from weathernext.cyclones import constants as cyclone_constants
    from weathernext.cyclones import direct_tracker_6h_v1_config
    from weathernext.utils import casting, checkpoint, data_utils, fiddle_config_io
    from weathernext.weathernext2 import fgn
except ImportError:
    OptionalDependencyFailure("weathernext")
    casting = None
    chex = None
    checkpoint = None
    data_utils = None
    cyclone_constants = None
    direct_tracker_6h_v1_config = None
    fgn = None
    fiddle_config_io = None
    hk = None
    jax = None
    jnp = None  # type: ignore[assignment]
    pd = None
    xarray_jax = None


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
_FAST_DIMS = ("time", "lead_time", "variable", "lat", "lon")
_STEP = np.timedelta64(6, "h")
KNOTS_TO_METERS_PER_SECOND = 0.514444


@dataclasses.dataclass(frozen=True)
class FastSettings:
    """GPU fast-path settings, passed as ``fast=FastSettings(...)``.

    Parameters
    ----------
    direct_step : bool, optional
        Skip repeated coordinate handling for native outputs, by default True.
        Disabled during cyclone tracking.
    attention_block : int | None, optional
        Queries per block when the fused kernel is off. None uses the model
        default (512, Mini: 128); 0 keeps upstream attention.
    attention_kernel : bool | Literal["interpret"], optional
        Use fused Pallas/Triton attention on CUDA, by default True.
        "interpret" also evaluates the kernel with plain JAX on CPU.
    kernel_products : KernelProducts, optional
        Fused product precision: "float16" (default) or "tf32".
        Both accumulate in float32; float16 rounds the factors.
    decoder_block : int, optional
        Grid points per decoder block, by default 65536; 0 disables blocking.
        Smaller blocks reduce memory use.
    encoder_block : int, optional
        Mesh nodes per encoder block; 0 (default) disables blocking.
    sender_block : int, optional
        Sending nodes per encoder/decoder block, by default 65536.
    """

    direct_step: bool = True
    attention_block: int | None = None
    attention_kernel: bool | Literal["interpret"] = True
    kernel_products: KernelProducts = "float16"
    decoder_block: int = 65536
    encoder_block: int = 0
    sender_block: int = 65536

    def __post_init__(self) -> None:
        sizes = ("attention_block", "decoder_block", "encoder_block", "sender_block")
        for name in sizes:
            size = getattr(self, name)
            if not isinstance(size, int) and not (name == sizes[0] and size is None):
                raise ValueError(f"{name} must be an integer")
            if (size or 0) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.sender_block < 1:
            raise ValueError("sender_block must be positive")
        if self.attention_kernel not in (True, False, "interpret"):
            raise ValueError(f"Unknown attention_kernel: {self.attention_kernel!r}")
        if self.kernel_products not in get_args(KernelProducts):
            raise ValueError(f"Unknown kernel_products: {self.kernel_products!r}")


@dataclasses.dataclass(frozen=True)
class _FastLayout:
    """Cached dataset metadata for assembling inputs without host field copies."""

    inputs: list[tuple[str, tuple, str, Any]]
    outputs: list[tuple[str, int | None]]
    input_coords: dict[str, tuple]
    target_coords: dict[str, tuple]
    forcing_coords: dict[str, tuple]
    targets: list[tuple[str, tuple, tuple, Any]]
    forcings: list[tuple[str, tuple]]
    progress: dict[str, Any]
    cyclone: list[str]
    lat: np.ndarray
    lon: np.ndarray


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
    ATTENTION_BLOCK: int = 512
    fast: bool = False
    _jit_compile: bool = False
    reduced_precision: bool = False
    _input_coords_cache: xr.DataArray | None = None

    def __init__(
        self,
        ckpt: "fgn.CheckPoint",
        land_sea_mask: np.ndarray,
        geopotential_at_surface: np.ndarray,
        jit_compile: bool = True,
        track_cyclones: bool = False,
        fast: bool | FastSettings = False,
        reduced_precision: bool = False,
    ):
        super().__init__()

        if not isinstance(reduced_precision, bool):
            raise ValueError("reduced_precision must be a bool")
        if reduced_precision and not fast:
            raise ValueError("reduced_precision=True requires fast=True")
        self.fast = bool(fast)
        self.fast_settings = fast if isinstance(fast, FastSettings) else FastSettings()
        self.reduced_precision = reduced_precision
        self._jit_compile = jit_compile
        self._fast_steps: dict[bool, Callable] = {}
        self._fast_params: tuple[Any, Any] | None = None
        if self.fast:
            self.register_buffer(
                "_fast_input_index",
                torch.tensor(
                    [self.OUTPUT_VARIABLES.index(v) for v in self.INPUT_VARIABLES]
                ),
                persistent=False,
            )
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
        self._checkpoint_forward = self.run_forward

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
        if not self.fast:
            return _jax_signature(self.INPUT_VARIABLES, 6, self.land_sea_mask.shape)
        if self._input_coords_cache is None:
            self._input_coords_cache = _jax_signature(
                self.INPUT_VARIABLES, 6, self.land_sea_mask.shape
            )
        return self._input_coords_cache.copy(deep=False)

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
        fast: bool | FastSettings = False,
        reduced_precision: bool = False,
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
        fast : bool | FastSettings, optional
            Enable optimized kernels or supply tuning settings, by default False.
        reduced_precision : bool, optional
            Use bfloat16 activations with ``fast``, by default False (float32).
            Normalization remains float32; forecasts may differ slightly.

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
            fast=fast,
            reduced_precision=reduced_precision,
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
        run_forward = self._transform()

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

    def _transform(self, on_gpu: bool | None = None) -> "hk.Transformed":
        """Haiku-transformed predictor of the checkpoint's configuration.

        Parameters
        ----------
        on_gpu : bool | None, optional
            None (default) builds upstream's network. A bool builds the
            network of the fast path for a GPU or for another device, see
            :meth:`_fast_configure`.
        """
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
        inner_wrappers = [] if on_gpu is None else self._fast_configure(config, on_gpu)

        config_inference = fgn.PredictorConfig(
            task=task_config,
            predictor_constructor=config.predictor_constructor,
            predictor_kwargs=config.predictor_kwargs,
            predictor_wrappers=[*inner_wrappers, *config.predictor_wrappers[:-1]],
        )

        @hk.transform
        def run_forward(
            inputs: xr.Dataset, targets_template: xr.Dataset, forcings: xr.Dataset
        ) -> xr.Dataset:
            predictor = fgn.construct_predictor(config_inference)
            return predictor(
                inputs, targets_template=targets_template, forcings=forcings
            )

        return run_forward

    def _fast_configure(self, config: Any, on_gpu: bool) -> list[dict[str, Any]]:
        """Swap the fast modules into a copy of the model configuration.

        Returns the predictor wrappers to apply innermost.
        """
        settings = self.fast_settings
        network = config.predictor_kwargs["noisy_function_kwargs"]
        attention = self._fast_attention(on_gpu)
        if attention is not None:
            network["mesh_model_ctor"] = use_fast_mesh_transformer(
                network["mesh_model_ctor"], attention
            )
        for constructor, block in (
            ("mesh_to_grid_model_ctor", settings.decoder_block),
            ("points_to_mesh_model_ctor", settings.encoder_block),
        ):
            if block:
                network[constructor] = use_blocked_points_mesh(
                    network[constructor], block, settings.sender_block
                )
            if on_gpu and isinstance(self, WeatherNext2):
                network[constructor] = functools.partial(
                    batched_points_mesh, network[constructor]
                )
        if not self.reduced_precision:
            return []
        config.predictor_kwargs["noise_generator_constructor"] = draw_noise_in_float32(
            config.predictor_kwargs["noise_generator_constructor"]
        )
        return [{"constructor": casting.Bfloat16Cast}]

    def _fast_attention(self, on_gpu: bool) -> Callable | None:
        """Mesh attention of the fast path on a kind of device, None for upstream's."""
        settings = self.fast_settings
        cache_dir = Package.default_cache("weathernext2_attention_plans")
        kernel = settings.attention_kernel
        if kernel and (on_gpu or kernel == "interpret"):
            logger.debug("WeatherNext 2 fast path: fused attention kernel")
            return functools.partial(
                FusedTileAttention,
                cache_dir=cache_dir,
                products=settings.kernel_products,
                interpret=not on_gpu,
            )
        block = settings.attention_block
        if block is None:
            block = self.ATTENTION_BLOCK
        if block:
            logger.debug("WeatherNext 2 fast path: block-sparse attention")
            return functools.partial(
                BlockSparseAttention, queries=block, cache_dir=cache_dir
            )
        return None

    def _fast_step(self, on_gpu: bool) -> Callable:
        """Cache a CPU/GPU step returning fields, cyclone diagnostics, and next key."""
        if on_gpu not in self._fast_steps:
            apply = self._transform(on_gpu if self.fast else None).apply

            def step(
                params: Any,
                rng: "chex.PRNGKey",
                state: "jax.Array",
                progress_inputs: dict[str, "jax.Array"],
                progress_targets: dict[str, "jax.Array"],
            ) -> tuple["jax.Array", "jax.Array", "chex.PRNGKey"]:
                next_rng, step_rng = jax.random.split(rng)
                output, cyclone = self._fast_apply(
                    apply, params, step_rng, state, progress_inputs, progress_targets
                )
                return output, cyclone, next_rng

            self._fast_steps[on_gpu] = jax.jit(step) if self._jit_compile else step
        return self._fast_steps[on_gpu]

    @functools.cached_property
    def _fast_layout(self) -> _FastLayout:
        """Dataset layout of the default path, captured once from a zero input."""
        signature = coord_array_like(
            self.input_coords(),
            {"time": np.array(["2000-01-01T00:00"], dtype="datetime64[ns]")},
        )
        signature = coord_array_like(signature, {"batch": [0]})
        zeros = from_torch(torch.zeros(signature.shape), signature)
        _, inputs, targets, forcings = _jax_inputs(self, zeros, 6, data_utils)

        in_names = list(self.INPUT_VARIABLES)
        levels = [int(level) for level in inputs.coords["level"].values]

        def state_index(name: str, dims: tuple) -> int | list[int] | None:
            keys = (
                [f"{name}::{level}" for level in levels]
                if "level" in dims
                else [f"{name}::"]
            )
            if not all(INV_VOCAB.get(k) in in_names for k in keys):
                return None
            index = [in_names.index(INV_VOCAB[k]) for k in keys]
            return index if "level" in dims else index[0]

        input_fields = []
        for name, var in inputs.data_vars.items():
            field: tuple[str, tuple, str, Any]
            index = state_index(name, var.dims)
            if index is not None:
                expect = ("batch", "time") + (("level",) if "level" in var.dims else ())
                if var.dims != expect + ("lat", "lon"):
                    raise ValueError(f"Unexpected layout of {name}: {var.dims}")
                field = (name, var.dims, "state", index)
            elif "batch" not in var.dims:
                field = (name, var.dims, "static", np.asarray(var.values))
            else:
                field = (name, var.dims, "progress", None)
            input_fields.append(field)

        output_fields = []
        for variable in self.OUTPUT_VARIABLES:
            name, level = WB2Lexicon.VOCAB[variable].split("::")
            output_fields.append((name, levels.index(int(level)) if level else None))

        def static_coords(dataset: xr.Dataset) -> dict[str, tuple]:
            return {
                str(k): (v.dims, np.asarray(v.values))
                for k, v in dataset.coords.items()
                if k != "batch"
            }

        return _FastLayout(
            inputs=input_fields,
            outputs=output_fields,
            input_coords=static_coords(inputs),
            target_coords=static_coords(targets),
            forcing_coords=static_coords(forcings),
            targets=[
                (str(k), v.dims, v.shape[1:], v.dtype)
                for k, v in targets.data_vars.items()
            ],
            forcings=[(str(k), v.dims) for k, v in forcings.data_vars.items()],
            progress={
                name: inputs[name].dtype
                for name, _, kind, _ in input_fields
                if kind == "progress"
            },
            cyclone=[str(k) for k in targets.data_vars if k.startswith("cyclone")],
            lat=np.asarray(inputs.coords["lat"].values),
            lon=np.asarray(inputs.coords["lon"].values),
        )

    def _fast_apply(
        self,
        apply_fn: Callable,
        params: Any,
        rng: "chex.PRNGKey",
        state: "jax.Array",
        progress_inputs: dict[str, "jax.Array"],
        progress_targets: dict[str, "jax.Array"],
    ) -> tuple["jax.Array", "jax.Array"]:
        """One step from the state array to the output array, traced by JAX.

        ``state`` is ``[batch, lead_time, variable, lat, lon]`` in Earth2Studio
        order (latitude descending). xarray only describes the layout here; no
        field data leaves the device.
        """
        layout = self._fast_layout
        n_batch = state.shape[0]
        batch = {"batch": (("batch",), np.arange(n_batch))}
        state = state[..., ::-1, :]

        data_vars = {}
        for name, dims, kind, value in layout.inputs:
            if kind == "state":
                data_vars[name] = (dims, state[:, :, value])
            elif kind == "static":
                data_vars[name] = (dims, value)
            else:
                data_vars[name] = (dims, progress_inputs[name])
        inputs = xarray_jax.Dataset(
            data_vars=data_vars, coords={**layout.input_coords, **batch}
        )
        targets = xarray_jax.Dataset(
            data_vars={
                name: (dims, jnp.full((n_batch, *shape), jnp.nan, dtype=dtype))
                for name, dims, shape, dtype in layout.targets
            },
            coords={**layout.target_coords, **batch},
        )
        forcings = xarray_jax.Dataset(
            data_vars={
                name: (dims, progress_targets[name]) for name, dims in layout.forcings
            },
            coords={**layout.forcing_coords, **batch},
        )

        prediction = apply_fn(params, rng, inputs, targets, forcings)

        def field(name: str) -> "jax.Array":
            array = prediction[name]
            order = ("batch", "time") + (("level",) if "level" in array.dims else ())
            array = array.transpose(*order, "lat", "lon")
            return xarray_jax.unwrap_data(array)[:, 0]

        fields = {
            name: field(name) for name in dict.fromkeys(n for n, _ in layout.outputs)
        }
        output = jnp.stack(
            [
                fields[name] if level is None else fields[name][:, level]
                for name, level in layout.outputs
            ],
            axis=1,
        )[..., ::-1, :]
        cyclone = (
            jnp.stack([field(name) for name in layout.cyclone], axis=1)
            if self.track_cyclones and layout.cyclone
            else jnp.zeros((n_batch, 0), dtype=output.dtype)
        )
        return output, cyclone

    def _fast_progress(
        self, start: np.datetime64, n_batch: int
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Year and day progress features of the two input times and the target."""
        layout = self._fast_layout
        offsets = np.array([-1, 0, 1]) * _STEP
        datetimes = np.broadcast_to(start + offsets, (n_batch, 3))
        dataset = xr.Dataset(
            coords={
                "datetime": (("batch", "time"), datetimes),
                "lon": layout.lon,
            }
        )
        data_utils.add_derived_vars(dataset)
        values = {
            name: np.asarray(dataset[name].values, dtype=dtype)
            for name, dtype in layout.progress.items()
        }
        return (
            {name: v[:, :2] for name, v in values.items()},
            {name: v[:, 2:] for name, v in values.items()},
        )

    @staticmethod
    def _fast_state(tensor: torch.Tensor) -> "jax.Array":
        """Copy into JAX-owned storage to avoid recompilation for shared buffers."""
        return jnp.array(jax.dlpack.from_dlpack(tensor.contiguous()), copy=True)

    def _fast_run(
        self,
        states: list[torch.Tensor],
        valid_times: list[np.datetime64],
        keys: list[Any],
    ) -> tuple[list[torch.Tensor], list["jax.Array"], list[np.ndarray]]:
        """Run the compiled step for each forecast of a call.

        Parameters
        ----------
        states : list[torch.Tensor]
            Per forecast, the two input frames ``[batch, 2, variable, lat,
            lon]`` on the model's device
        valid_times : list[np.datetime64]
            Per forecast, the valid time of its latest input frame
        keys : list[Any]
            Per forecast, its PRNG key

        Returns
        -------
        tuple[list[torch.Tensor], list[jax.Array], list[np.ndarray]]
            Per forecast: output ``[batch, variable, lat, lon]`` on the
            device, cyclone fields (empty unless tracked) and the next key
        """
        jax_device = self.get_jax_device_from_tensor(self.device_buffer)
        step = self._fast_step(self.device_buffer.device.type == "cuda")
        outputs, cyclones, next_keys = [], [], []
        with jax.default_device(jax_device):
            if self._fast_params is None or self._fast_params[0] != jax_device:
                self._fast_params = (
                    jax_device,
                    jax.device_put(self.ckpt.params, jax_device),
                )
            params = self._fast_params[1]
            for state, valid_time, key in zip(states, valid_times, keys):
                output, cyclone, next_key = step(
                    params,
                    np.asarray(key),
                    self._fast_state(state),
                    *self._fast_progress(valid_time, state.shape[0]),
                )
                outputs.append(torch.from_dlpack(output))
                cyclones.append(cyclone)
                next_keys.append(np.asarray(next_key))
        return outputs, cyclones, next_keys

    def _fast_tensor(self, x: xr.DataArray) -> torch.Tensor:
        """Values of ``x`` in float32 on the model's device."""
        tensor, _ = x.e2s.to_torch()
        return tensor.detach().to(device=self.device_buffer.device, dtype=torch.float32)

    def _fast_track(self, cyclones: list["jax.Array"], packed: xr.DataArray) -> None:
        """Record each forecast's cyclone fields for deferred tracking."""
        layout = self._fast_layout
        for t, cyclone in enumerate(cyclones):
            fields = np.asarray(cyclone)
            self._record_cyclone_fields(
                xr.Dataset(
                    {
                        name: (("batch", "time", "lat", "lon"), fields[:, i, None])
                        for i, name in enumerate(layout.cyclone)
                    },
                    coords={"lat": layout.lat, "lon": layout.lon},
                ),
                self.output_coords(packed.isel(time=slice(t, t + 1))),
                forecast_index=t,
            )

    def _fast_carry(
        self, history: xr.DataArray | None, direct: dict | None, keys: list[Any]
    ) -> dict[str, Any]:
        """Build continuation state; direct steps rebuild history when needed."""
        state = {
            "history": history,
            "keys": keys,
            "cyclone_fields": self._cyclone_fields,
        }
        if self.fast:
            state["direct"] = direct
        return state

    def _fast_forward(
        self, x: xr.DataArray, keys: list[Any]
    ) -> tuple[xr.DataArray, dict[str, Any]]:
        """Counterpart of the shared JAX forward that keeps fields on the device."""
        if not self.fast:
            # Rebuilding history can promote the caller's forecast.
            if x.dtype != np.float32:
                return _jax_forward(self, x, keys, 6, jax, data_utils)
            self.output_coords(x)
        handshake_time(x)
        packed, restore = batch_func()._compress_array(self, x)
        signature = self.output_coords(packed)
        tensor = self._fast_tensor(packed)
        lead = packed.lead_time.values[-1]
        outputs, cyclones, next_keys = self._fast_run(
            list(tensor.unbind(dim=1)), list(packed.time.values + lead), keys
        )
        if self.track_cyclones:
            self._fast_track(cyclones, packed)
        y = restore(
            from_torch(torch.stack(outputs, dim=1)[:, :, None], signature, name=x.name)
        )
        y.encoding = copy.deepcopy(x.encoding)
        direct = None
        if (
            self.fast
            and self.fast_settings.direct_step
            and not self.track_cyclones
            and x.dims == _FAST_DIMS
        ):
            direct = {
                "latest": tensor[0, :, -1].clone(),
                "time": packed.time.values.copy(),
                "lead": lead,
                "template": coord_array_like(x),
            }
        history = x.isel(lead_time=slice(-1, None)).copy(deep=True)
        return y, self._fast_carry(history, direct, next_keys)

    def _fast_direct_step(
        self, y: xr.DataArray, state: dict
    ) -> tuple[xr.DataArray, dict] | None:
        """Advance a native-layout output, or return None for shared validation."""
        direct = state.get("direct")
        n_out = len(self.OUTPUT_VARIABLES)
        if (
            direct is None
            or y.dims != _FAST_DIMS
            or y.shape[:3] != (len(state["keys"]), 1, n_out)
            or y.shape[3:] != self.land_sea_mask.shape
            or y.lead_time.values[0] != direct["lead"] + _STEP
            or not np.array_equal(y.time.values, direct["time"])
            or not np.array_equal(y.coords["variable"].values, self.OUTPUT_VARIABLES)
            or any(
                y.attrs.get(key) != direct["template"].attrs.get(key)
                for key in (E2S_GRID_ID, E2S_CRS, "crs")
            )
            or not all(
                np.array_equal(
                    y.coords[name].values, direct["template"].coords[name].values
                )
                for name in ("lat", "lon")
            )
        ):
            return None
        latest = self._fast_tensor(y)[:, 0].index_select(1, self._fast_input_index)
        frames = torch.stack((direct["latest"].to(latest.device), latest), dim=1)
        lead = y.lead_time.values[0]
        outputs, _, next_keys = self._fast_run(
            list(frames[:, None].unbind(dim=0)),
            list(direct["time"] + lead),
            state["keys"],
        )
        signature = coord_array_like(y, {"lead_time": y.lead_time.values + _STEP})
        y_next = from_torch(torch.cat(outputs)[:, None], signature, name=y.name)
        y_next.encoding = copy.deepcopy(y.encoding)
        direct = {
            **direct,
            "latest": latest,
            "lead": lead,
            "template": coord_array_like(y),
        }
        return y_next, self._fast_carry(None, direct, next_keys)

    def _fast_history(self, state: dict) -> xr.DataArray:
        """Previous input frame of a state, rebuilt if the direct step left none."""
        if state["history"] is not None:
            return state["history"]
        direct = state["direct"]
        signature = coord_array_like(
            direct["template"].isel(lead_time=slice(-1, None)),
            {
                "variable": np.array(self.INPUT_VARIABLES),
                "lead_time": np.array([direct["lead"]]),
            },
        )
        return from_torch(
            direct["latest"][:, None], signature, name=direct["template"].name
        )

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

    def _device_forward(self, x: xr.DataArray) -> Callable | None:
        """The default GPU predictor shares device I/O without fast kernels."""
        if self.fast or (
            isinstance(self, WeatherNext2)
            and self._jit_compile
            and not self.track_cyclones
            and self.device_buffer.is_cuda
            and self.run_forward is self._checkpoint_forward
            and isinstance(x, xr.DataArray)
        ):
            return self._fast_forward
        return None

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
        return _jax_initialize(
            self, x, 6, jax, data_utils, forward=self._device_forward(x)
        )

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
        if self.fast:
            result = self._fast_direct_step(y, state)
            if result is not None:
                return result
            state = {**state, "history": self._fast_history(state)}
        return _jax_step(
            self, y, state, 6, jax, data_utils, forward=self._device_forward(y)
        )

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
    fast : bool | FastSettings, optional
        Enable GPU-resident inference or supply tuning settings, by default False.
    reduced_precision : bool, optional
        Use bfloat16 activations with ``fast``, by default False (float32).
        Normalization remains float32; forecasts may differ slightly.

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

    Run the GPU-resident path, and trade some of its speed for memory:

    >>> from earth2studio.models.px.weathernext2_cyclones import FastSettings
    >>> package = WeatherNext2CyclonesMini.load_default_package()
    >>> model = WeatherNext2CyclonesMini.load_model(package, fast=True)
    >>> model = WeatherNext2CyclonesMini.load_model(
    ...     package, fast=FastSettings(encoder_block=4096)
    ... )

    Badges
    ------
    region:global class:medium-range product:wind product:precip product:temp product:atmos
    product:ocean year:2026 gpu:40gb provider:google backend:jax
    """

    MODEL_NAME = "WeatherNextCyclones_Mini"
    ATTENTION_BLOCK = 128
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
    members are available; ``load_model`` selects member 1 by default. For an
    ensemble, spread the members evenly over all four checkpoints, each member
    using one checkpoint for its whole forecast.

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
    fast : bool | FastSettings, optional
        Enable GPU-resident inference or supply tuning settings, by default False.
    reduced_precision : bool, optional
        Use bfloat16 activations with ``fast``, by default False (float32).
        Normalization remains float32; forecasts may differ slightly.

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

    Run the GPU-resident path, and trade some of its speed for memory:

    >>> from earth2studio.models.px.weathernext2_cyclones import FastSettings
    >>> package = WeatherNext2Cyclones.load_default_package()
    >>> model = WeatherNext2Cyclones.load_model(package, fast=True)
    >>> model = WeatherNext2Cyclones.load_model(
    ...     package, fast=FastSettings(encoder_block=4096)
    ... )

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
        fast: bool | FastSettings = False,
        reduced_precision: bool = False,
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
        fast : bool | FastSettings, optional
            Enable optimized attention and graph kernels, by default False.
        reduced_precision : bool, optional
            Use bfloat16 activations with ``fast``, by default False (float32).
            Normalization remains float32; forecasts may differ slightly.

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
            fast=fast,
            reduced_precision=reduced_precision,
        )


@check_optional_dependencies()
class WeatherNext2(WeatherNext2Cyclones):
    """WeatherNext 2 operational medium-range forecast model.

    This wrapper uses Google DeepMind's operational 0.25 degree
    ``WeatherNext2_<2025`` checkpoint family, trained on data through 2024,
    fine-tuned on ECMWF HRES and designed to start from operational HRES initial
    conditions. Four trained checkpoint members are available; ``load_model``
    selects member 1 by default and ``checkpoint_member`` selects another.

    To match the paper's ensemble, spread the members evenly over all four
    checkpoints, each member using one checkpoint for its whole forecast: load
    one model per checkpoint and give each the same number of members.

    It differs from :class:`WeatherNext2Cyclones` (an independent training run)
    in its weights and in also taking and predicting 100 m wind (``u100m``,
    ``v100m``). Preprocessing, rollout, random number handling and cyclone
    tracking are shared.

    Compiled float32 inference on CUDA keeps fields on the device when cyclone
    tracking is off. ``fast=True`` additionally changes the network kernels.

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
    fast : bool | FastSettings, optional
        Enable optimized attention and graph kernels, by default False.
    reduced_precision : bool, optional
        Use bfloat16 activations with ``fast``, by default False (float32).
        Normalization remains float32; forecasts may differ slightly.

    Examples
    --------
    Load the second operational checkpoint member:

    >>> model = WeatherNext2.load_model(
    ...     WeatherNext2.load_default_package(), checkpoint_member=2
    ... )
    >>> x = model(x)

    Enable optimized kernels and tune their memory use:

    >>> from earth2studio.models.px.weathernext2_cyclones import FastSettings
    >>> package = WeatherNext2.load_default_package()
    >>> model = WeatherNext2.load_model(package, fast=True)
    >>> model = WeatherNext2.load_model(
    ...     package, fast=FastSettings(encoder_block=4096)
    ... )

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
