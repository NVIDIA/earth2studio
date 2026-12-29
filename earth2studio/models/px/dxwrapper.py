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

from collections.abc import Generator
from copy import deepcopy
from typing import Any, Protocol, cast

import numpy as np
import torch
import xarray as xr

from earth2studio.grids import infer_grid
from earth2studio.models.dx import DiagnosticModel
from earth2studio.models.px.base import PrognosticModel
from earth2studio.models.px.utils import PrognosticMixin
from earth2studio.utils import (
    coord_array,
    coord_array_like,
    handshake_coords,
    handshake_dim,
    handshake_nonempty,
    handshake_size,
)
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.interp import LatLonInterpolation
from earth2studio.utils.type import CoordinateSystem


def _convert_to_2d(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if lat.ndim == lon.ndim == 1:
        return np.meshgrid(lat, lon, indexing="ij")
    return lat, lon


def _can_concat_directly(px: CoordinateSystem, dx: CoordinateSystem) -> bool:
    try:
        handshake_dim(px, dx.dims)
        for dim in dx.dims:
            if dim != "variable":
                handshake_size(px, dim, dx.sizes[dim])
                if dim in px.coords or dim in dx.coords:
                    handshake_coords(px, dx, dim)
        handshake_coords(px, dx, [k for k in ("lat", "lon") if k in dx.coords])
    except (ValueError, KeyError):
        return False
    return True


def _can_concat_with_subregion(px: CoordinateSystem, dx: CoordinateSystem) -> bool:
    try:
        handshake_dim(px, dx.dims)
        handshake_dim(px, "lat")
        handshake_dim(px, "lon")
    except (ValueError, KeyError):
        return False
    for dim in px.dims:
        if dim == "variable":
            continue
        if dim not in ("lat", "lon"):
            try:
                handshake_size(px, dim, dx.sizes[dim])
                if dim in px.coords or dim in dx.coords:
                    handshake_coords(px, dx, dim)
            except (ValueError, KeyError):
                return False
        else:
            indices = px.get_index(dim).get_indexer(dx.coords[dim].values)
            if not len(indices) or np.any(indices < 0) or np.any(np.diff(indices) != 1):
                return False
    return True


def _equal(a: Any, b: Any) -> bool:
    """Compare metadata values, tolerating arrays."""
    try:
        return bool(np.all(a == b)) and np.shape(a) == np.shape(b)
    except Exception:
        return False


class PrepareInputCoordsDefault:
    """Plan variable selection and geographic interpolation without field allocation."""

    def __call__(
        self, px_coords: CoordinateSystem, dx_coords: CoordinateSystem
    ) -> CoordinateSystem:
        if "variable" not in dx_coords.dims:
            return coord_array_like(px_coords).copy(deep=True)
        spatial = tuple(dx_coords.attrs.get("dims", dx_coords.dims[-2:]))
        source_spatial = tuple(px_coords.attrs.get("dims", px_coords.dims[-2:]))
        same_grid = spatial == source_spatial and all(
            k in px_coords.coords and np.array_equal(px_coords.coords[k], v)
            for k, v in dx_coords.coords.items()
            if set(v.dims).intersection(spatial)
        )
        if same_grid:
            result = coord_array_like(
                px_coords, {"variable": dx_coords.coords["variable"].variable}
            ).copy(deep=True)
            # A nested declaration may require the registered identity of this exact grid.
            for key in ("earth2studio_grid_id", "earth2studio_crs"):
                if key in dx_coords.attrs:
                    result.attrs[key] = deepcopy(dx_coords.attrs[key])
        else:
            grid = dx_coords.attrs.get("earth2studio_grid_id")
            if grid is None:
                grid = infer_grid(dx_coords)
            removed = {*source_spatial, "variable"}
            coords = {
                k: v.variable.copy(deep=True)
                for k, v in px_coords.coords.items()
                if not removed.intersection(v.dims)
            }
            coords["variable"] = dx_coords.coords["variable"].variable.copy(deep=True)
            attrs = deepcopy(px_coords.attrs)
            for key in (
                "earth2studio_grid_id",
                "earth2studio_crs",
                "dims",
                "shape",
                "topology",
                "type",
                "crs",
            ):
                attrs.pop(key, None)
            leading = px_coords.dims[: -len(source_spatial)]
            result = coord_array(
                (*leading, *spatial),
                coords,
                grid=grid,
                sizes={d: px_coords.sizes[d] for d in leading if d != "variable"},
                dynamic=px_coords.attrs.get("earth2studio_dynamic_dims", ()),
                attrs=attrs,
                dtype=px_coords.dtype,
                name=px_coords.name,
            )
        result.encoding = deepcopy(px_coords.encoding)
        return result


class _RectilinearEdgeInterpolation(torch.nn.Module):
    """Use the existing interpolation kernel with separate seam columns."""

    def __init__(
        self, lat: np.ndarray, lon: np.ndarray, lat_out: np.ndarray, lon_out: np.ndarray
    ) -> None:
        super().__init__()
        seam = None
        longitude = lon.astype(np.float64)
        ascending = longitude[-1] > longitude[0]
        turns = (longitude - longitude[0]) / 360.0
        periodic = lon.size > 1 and np.allclose(
            turns,
            np.arange(lon.size) / lon.size * (1 if ascending else -1),
            rtol=0,
            atol=1e-7,
        )
        latitude = lat.astype(np.float64)
        steps = np.diff(latitude)
        if periodic and steps.size and (np.all(steps > 0) or np.all(steps < 0)):
            bounds = latitude if steps[0] > 0 else latitude[::-1]
            if bounds[-1] == 90 and 0 < bounds[0] + 90 <= bounds[1] - bounds[0]:
                lat_out = np.where(lat_out == -90, bounds[0], lat_out)
            if bounds[0] == -90 and 0 < 90 - bounds[-1] <= bounds[-1] - bounds[-2]:
                lat_out = np.where(lat_out == 90, bounds[-1], lat_out)

            west, east = sorted((longitude[0], longitude[-1]))
            left = (east - 360 <= lon_out) & (lon_out < west)
            right = (east < lon_out) & (lon_out <= west + 360)
            columns = np.flatnonzero(left | right)
            if columns.size:
                seam = LatLonInterpolation(
                    *_convert_to_2d(lat, np.array([east, west + 360])),
                    *_convert_to_2d(lat_out, lon_out[columns] + 360.0 * left[columns]),
                )
                self.register_buffer("columns", torch.from_numpy(columns))
                self.ends = [-1, 0] if ascending else [0, -1]

        self.seam = seam
        self.interior = LatLonInterpolation(
            *_convert_to_2d(lat, lon), *_convert_to_2d(lat_out, lon_out)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        result = self.interior(values)
        if self.seam is not None:
            result[..., self.columns] = self.seam(values[..., self.ends])
        return result


class PrepareInputTensorDefault:
    """Select labelled variables and interpolate only when geographic grids differ.

    Rectilinear global longitude grids wrap across the adjacent seam cell. A
    missing pole within one latitude step is copied from the nearest row when
    the opposite pole is present. Other out-of-coverage points remain NaN.
    """

    def __init__(self) -> None:
        self._cache: tuple[tuple[np.ndarray, ...], torch.nn.Module] | None = None

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray, dx_coords: CoordinateSystem) -> xr.DataArray:
        signature = PrepareInputCoordsDefault()(x, dx_coords)
        if "variable" not in dx_coords.dims:
            return x.copy(deep=True)
        selected = x.sel(variable=dx_coords.coords["variable"].values)
        lat, lon = x.lat, x.lon
        lat_out, lon_out = signature.lat, signature.lon
        axes = (lat.values, lon.values, lat_out.values, lon_out.values)
        rectilinear = (
            lat.dims == lat_out.dims == ("lat",)
            and lon.dims == lon_out.dims == ("lon",)
            and all(axis.size for axis in axes)
        )
        coordinates = (
            axes
            if rectilinear
            else (*_convert_to_2d(*axes[:2]), *_convert_to_2d(*axes[2:]))
        )
        tensor = selected.e2s.to_torch()[0]
        if not (
            np.array_equal(coordinates[0], coordinates[2])
            and np.array_equal(coordinates[1], coordinates[3])
        ):
            cache = self._cache
            if cache is None or any(
                not np.array_equal(a, b) for a, b in zip(coordinates, cache[0])
            ):
                interp = (
                    _RectilinearEdgeInterpolation(*axes)
                    if rectilinear
                    else LatLonInterpolation(*coordinates)
                )
                cache = tuple(a.copy() for a in coordinates), interp
                self._cache = cache
            tensor = cache[1].to(tensor.device)(tensor)
        result = from_torch(tensor, signature)
        result.encoding = deepcopy(x.encoding)
        return result


class PrepareOutputCoordsDefault:
    """Plan concatenation on the final diagnostic grid, with an optional base crop."""

    def __call__(
        self, px_coords: CoordinateSystem, dx_coords: list[CoordinateSystem]
    ) -> CoordinateSystem:
        target = dx_coords[-1]
        for source in dx_coords:
            handshake_dim(source, target.dims)
            for dim in target.dims:
                if dim != "variable":
                    handshake_size(source, dim, target.sizes[dim])
                    if dim in source.coords or dim in target.coords:
                        handshake_coords(source, target, dim)
            handshake_coords(
                source, target, [k for k in ("lat", "lon") if k in target.coords]
            )
        sources = dx_coords
        if _can_concat_directly(px_coords, target) or _can_concat_with_subregion(
            px_coords, target
        ):
            sources = [px_coords, *sources]
        result = coord_array_like(
            target,
            {
                "variable": np.concatenate(
                    [c.coords["variable"].values for c in sources]
                )
            },
        ).copy(deep=True)
        result.encoding = deepcopy(target.encoding)
        return result


class PrepareOutputTensorDefault(torch.nn.Module):
    """Concatenate diagnostics and, where compatible, the base field or its crop."""

    @torch.inference_mode()
    def forward(self, px_x: xr.DataArray, dx_x: list[xr.DataArray]) -> xr.DataArray:
        """Combine compatible fields on the final diagnostic's labelled grid."""
        signature = PrepareOutputCoordsDefault()(px_x, dx_x)
        target = dx_x[-1]
        sources = dx_x
        if _can_concat_directly(px_x, target):
            sources = [px_x, *sources]
        elif _can_concat_with_subregion(px_x, target):
            sources = [px_x.sel(lat=target.lat, lon=target.lon), *sources]
        tensors = [x.e2s.to_torch()[0] for x in sources]
        device = tensors[-1].device
        result = from_torch(
            torch.cat(
                [t.to(device) for t in tensors], dim=target.get_axis_num("variable")
            ),
            signature,
        )
        result.encoding = deepcopy(target.encoding)
        return result


class PrepareDxInputCoords(Protocol):
    """Signature-only preparation of diagnostic input."""

    def __call__(
        self, px_coords: CoordinateSystem, dx_coords: CoordinateSystem
    ) -> CoordinateSystem: ...


class PrepareDxInputTensor(Protocol):
    """Preparation of a diagnostic's labelled input field."""

    def __call__(
        self, x: xr.DataArray, dx_coords: CoordinateSystem
    ) -> xr.DataArray: ...


class PrepareOutputCoords(Protocol):
    """Signature-only preparation of composed output."""

    def __call__(
        self, px_coords: CoordinateSystem, dx_coords: list[CoordinateSystem]
    ) -> CoordinateSystem: ...


class PrepareOutputTensor(Protocol):
    """Preparation of the composed labelled output field."""

    def __call__(
        self, px_x: xr.DataArray, dx_x: list[xr.DataArray]
    ) -> xr.DataArray: ...


class DiagnosticWrapper(torch.nn.Module, PrognosticMixin):
    """Compose a native DataArray prognostic with one or more diagnostics.

    Preparation callables customize signature planning, interpolation and output
    concatenation. Tensor-named preparation slots now consume labelled fields.
    The explicit state retains the nested prognostic continuation and any fields
    that are absent from the published diagnostic grid.
    """

    def __init__(
        self,
        px_model: PrognosticModel,
        dx_model: DiagnosticModel | list[DiagnosticModel],
        prepare_dx_input_coords: (
            PrepareDxInputCoords | list[PrepareDxInputCoords] | None
        ) = None,
        prepare_dx_input_tensor: (
            PrepareDxInputTensor | list[PrepareDxInputTensor] | None
        ) = None,
        prepare_output_coords: PrepareOutputCoords | None = None,
        prepare_output_tensor: PrepareOutputTensor | None = None,
    ) -> None:
        super().__init__()
        self._rng: torch.Generator | None = None
        self.px_model = px_model
        self.dx_model = torch.nn.ModuleList(
            dx_model if isinstance(dx_model, list) else [dx_model]
        )
        if not len(self.dx_model):
            raise ValueError("At least one diagnostic is required")
        count = len(self.dx_model)
        self.prepare_dx_input_coords = (
            [PrepareInputCoordsDefault() for _ in range(count)]
            if prepare_dx_input_coords is None
            else (
                prepare_dx_input_coords
                if isinstance(prepare_dx_input_coords, list)
                else [prepare_dx_input_coords] * count
            )
        )
        self.prepare_dx_input_tensor = (
            [PrepareInputTensorDefault() for _ in range(count)]
            if prepare_dx_input_tensor is None
            else (
                prepare_dx_input_tensor
                if isinstance(prepare_dx_input_tensor, list)
                else [prepare_dx_input_tensor] * count
            )
        )
        for name in ("prepare_dx_input_coords", "prepare_dx_input_tensor"):
            if len(getattr(self, name)) != count:
                raise ValueError(
                    f"Length of {name} must match number of diagnostic models"
                )
        self.prepare_output_coords = (
            prepare_output_coords or PrepareOutputCoordsDefault()
        )
        self.prepare_output_tensor = (
            prepare_output_tensor or PrepareOutputTensorDefault()
        )

    @property
    def stochastic(self) -> bool:  # type: ignore[override]
        """Whether any nested model is stochastic."""
        return any(
            getattr(model, "stochastic", False)
            for model in [self.px_model, *self.dx_model]
        )

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Set each stochastic component's random stream.

        Parameters
        ----------
        seed : int
            Base seed; each component receives a distinct offset.
        reset : bool, optional
            Reset initialized component streams, by default True.
        """
        for index, model in enumerate([self.px_model, *self.dx_model]):
            if getattr(model, "stochastic", False):
                model.set_rng(seed + index, reset=reset)
        if reset or self._rng is None:
            self._rng = torch.Generator().manual_seed(seed)

    def input_coords(self) -> CoordinateSystem:
        """Input coordinate system of the prognostic model.

        Returns
        -------
        CoordinateSystem
            Allocation-free DataArray input signature of the nested
            prognostic model.
        """
        return cast(CoordinateSystem, self.px_model.input_coords()).copy(deep=True)

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the prognostic model.

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate signature or DataArray to validate and transform.

        Returns
        -------
        CoordinateSystem
            Allocation-free DataArray output signature composed from the
            nested prognostic and diagnostic models.
        """
        px = cast(CoordinateSystem, self.px_model.output_coords(input_coords))
        dx = [
            m.output_coords(p(px.copy(deep=True), m.input_coords()))
            for m, p in zip(self.dx_model, self.prepare_dx_input_coords)
        ]
        return self.prepare_output_coords(px, dx)

    def _diagnose(self, x: xr.DataArray) -> xr.DataArray:
        outputs = [
            m(p(x.copy(deep=True), m.input_coords()))
            for m, p in zip(self.dx_model, self.prepare_dx_input_tensor)
        ]
        return self.prepare_output_tensor(x, outputs)

    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Advance the nested model once and diagnose its output, without hooks.

        Parameters
        ----------
        x : xr.DataArray
            Initial fields matching the nested model's input signature.

        Returns
        -------
        xr.DataArray
            Forecast transformed by the configured diagnostic pipeline and
            output preparation function.
        """
        return self.initialize(x)[0]

    def initialize(self, x: xr.DataArray) -> tuple[xr.DataArray, Any]:
        """Compute the first diagnosed forecast and its explicit continuation.

        Parameters
        ----------
        x : xr.DataArray
            Initial history matching the nested prognostic model's input signature.

        Returns
        -------
        tuple[xr.DataArray, Any]
            First diagnosed forecast and nested continuation state, retained native
            fields when needed, variable labels and diagnostic sampling seed.
            Iterator hooks are not applied.
        """
        handshake_nonempty(x)
        self.output_coords(x)
        px, state = self.px_model.initialize(x)
        seed = (
            int(torch.randint(2**31, (), generator=self._rng)) if self.stochastic else 0
        )
        return self._publish(px, state, seed)

    def _publish(
        self, px: xr.DataArray, state: Any, seed: int
    ) -> tuple[xr.DataArray, Any]:
        for index, model in enumerate(self.dx_model):
            if getattr(model, "stochastic", False):
                model.set_rng(seed + index, reset=True)
        y = self._diagnose(px)
        recoverable = (
            all(
                dim in y.coords and np.isin(px.coords[dim], y.coords[dim]).all()
                for dim in px.dims
                if dim in px.coords
            )
            and px.dims == y.dims
        )
        # A cropped or regridded publication cannot replace the native recurrence.
        private = None if recoverable else px.copy(deep=True)
        # Published metadata, to detect later edits (e.g. hooks) without
        # overwriting the private native grid description
        published = None if recoverable else (dict(y.attrs), dict(y.encoding), y.name)
        return y, (
            private,
            px.coords["variable"].values.copy(),
            state,
            seed + 1,
            deepcopy(published),
        )

    def step(self, y: xr.DataArray, state: Any) -> tuple[xr.DataArray, Any]:
        """Advance the nested continuation, applying edits to retained public fields.

        Parameters
        ----------
        y : xr.DataArray
            Previous diagnosed forecast. Edits to overlapping prognostic fields
            are transferred to the nested model's input.
        state : Any
            Wrapper continuation state returned by ``initialize`` or ``step``.

        Returns
        -------
        tuple[xr.DataArray, Any]
            Next diagnosed forecast and updated wrapper state, without hooks.
        """
        private, variables, nested, seed, published = state
        if private is None:
            px = y.sel(variable=variables).copy(deep=True)
        else:
            px = private.copy(deep=True)
            overlap = {
                dim: np.intersect1d(px.coords[dim], y.coords[dim])
                for dim in px.dims
                if dim in px.coords and dim in y.coords
            }
            if px.dims == y.dims and all(len(values) for values in overlap.values()):
                px.loc[overlap] = y.sel(overlap)
            # Keep the private native grid but carry over metadata edits made to
            # the public forecast (e.g. by hooks) relative to what was published
            attrs, encoding, name = published
            for target, current, original in (
                (px.attrs, y.attrs, attrs),
                (px.encoding, y.encoding, encoding),
            ):
                for key in original.keys() - current.keys():
                    target.pop(key, None)
                for key, value in current.items():
                    if key not in original or not _equal(value, original[key]):
                        target[key] = deepcopy(value)
            if y.name != name:
                px.name = y.name
        px, nested = self.px_model.step(px, state=deepcopy(nested))
        return self._publish(px, nested, seed)

    def create_iterator(self, x: xr.DataArray) -> Generator[xr.DataArray, None, None]:
        """Yield diagnosed forecasts, beginning with initialization's prediction.

        Parameters
        ----------
        x : xr.DataArray
            Initial history matching ``input_coords()``.

        Yields
        ------
        xr.DataArray
            Diagnosed forecasts after the rear hook. The front hook runs before
            subsequent steps; overlapping prognostic edits feed the nested model.
        """
        yield from self._default_create_iterator(x)
