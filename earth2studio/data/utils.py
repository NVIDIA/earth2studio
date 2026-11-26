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

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import tempfile
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from inspect import signature
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, TypeVar, cast, overload

import fsspec.asyn
import numpy as np
import obspec
import obstore as obs
import obstore.store
import pandas as pd
import pyarrow as pa
import torch
import xarray as xr
import zarr
import zarr.abc.store
import zarr.storage
from loguru import logger
from tqdm.asyncio import tqdm
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype

from earth2studio.data.base import (
    DataFrameSource,
    DataSource,
    ForecastFrameSource,
    ForecastSource,
)
from earth2studio.grids import (
    GridDefinition,
    Regridder,
    infer_grid,
    resolve_regridder,
    same_geometry,
    select_subset,
)
from earth2studio.utils.coords import (
    E2S_DYNAMIC_DIMS,
    E2S_KIND,
    E2S_SCHEMA_VERSION,
    E2S_STATISTICS,
)
from earth2studio.utils.interp import LatLonInterpolation
from earth2studio.utils.time import (
    leadtimearray_to_timedelta,
    normalize_time_precision,
    timearray_to_datetime,
    to_time_array,
)
from earth2studio.utils.time_statistics import (
    reduce_samples,
    source_lead_times,
    source_times,
    time_statistic_metadata,
)
from earth2studio.utils.type import (
    CoordSystem,
    FieldArray,
    LeadTimeArray,
    MemberArray,
    TimeArray,
    VariableArray,
)

try:
    import cupy as cp
except ImportError:
    cp = None

try:
    import cudf
except ImportError:
    cudf = None


def _offset_times(time: TimeArray, lead: np.timedelta64) -> TimeArray:
    """Offset times by a lead time, keeping nanosecond precision when possible.

    Parameters
    ----------
    time : TimeArray
        Timestamps to offset.
    lead : np.timedelta64
        Lead time to add to each timestamp.

    Returns
    -------
    np.ndarray
        Offset timestamps, as ``datetime64[ns]`` when representable.
    """
    # Avoid promoting climate-calendar dates to overflowing nanoseconds when
    # the offset can be represented exactly at the timestamps' own precision.
    unit = np.datetime_data(time.dtype)[0]
    coarse_lead = lead.astype(f"timedelta64[{unit}]")
    if coarse_lead == lead:
        lead = coarse_lead
    return cast(TimeArray, normalize_time_precision(np.asarray(time) + lead))


def _is_forecast_source(source: DataSource | ForecastSource) -> bool:
    """Return whether a source takes ``(time, lead_time, variable)`` requests.

    Wrappers that forward requests, such as :class:`RegriddedSource`, declare this
    through an ``is_forecast`` property; other sources by their call signature.

    Parameters
    ----------
    source : DataSource | ForecastSource
        Source to inspect.

    Returns
    -------
    bool
        True for a forecast source.
    """
    declared = getattr(source, "is_forecast", None)
    if isinstance(declared, bool):
        return declared
    return "lead_time" in signature(source.__call__).parameters


def _select_labels(
    array: xr.DataArray,
    dim: str,
    requested: np.ndarray,
    source: DataSource | ForecastSource,
) -> xr.DataArray:
    """Select requested labels; repeated labels (e.g. samples) are kept in order.

    Sources must return the requested ``time`` and ``lead_time`` labels. A source
    that returns other labels (for example times truncated to a day, or the
    nearest stored time) raises here rather than having data relabelled silently.
    """
    index = array.indexes[dim]
    requested = np.asarray(requested)
    if index.has_duplicates:
        # xarray cannot ``sel`` labels from a duplicated index; the source returned
        # one entry per request, so select positionally instead.
        if len(index) == len(requested) and np.array_equal(index.values, requested):
            return array
        missing = requested
    else:
        missing = requested[index.get_indexer(requested) < 0]
        if missing.size == 0:
            return array.sel({dim: requested})
    shown = ", ".join(str(value) for value in missing[:5])
    more = f" and {missing.size - 5} more" if missing.size > 5 else ""
    raise ValueError(
        f"{type(source).__name__} returned {dim} labels that do not match the "
        f"request: {shown}{more} not returned (returned: "
        f"{', '.join(str(v) for v in index.values[:5])}"
        f"{', ...' if len(index) > 5 else ''}). Data sources must label their "
        f"output with the requested {dim} values."
    )


def _is_ensemble_source(source: DataSource | ForecastSource) -> bool:
    """Return whether a source selects ensemble members through a ``member`` keyword.

    Ensemble sources follow :class:`~earth2studio.data.EnsembleDataSource` or
    :class:`~earth2studio.data.EnsembleForecastSource`. Wrappers that forward
    requests, such as :class:`RegriddedSource`, declare this through an
    ``is_ensemble`` property; other sources by their call signature.

    Parameters
    ----------
    source : DataSource | ForecastSource
        Source to inspect.

    Returns
    -------
    bool
        True for an ensemble source.
    """
    declared = getattr(source, "is_ensemble", None)
    if isinstance(declared, bool):
        return declared
    return "member" in signature(source.__call__).parameters


def _members(member: np.ndarray | None) -> dict[str, Any]:
    """Keyword arguments selecting ``member``, or none when it is not given."""
    return {} if member is None else {"member": member}


def _fetch_instantaneous(
    source: DataSource | ForecastSource,
    time: TimeArray,
    lead_time: LeadTimeArray,
    variable: Sequence[str],
    member: np.ndarray | None = None,
) -> xr.DataArray:
    variables = cast(VariableArray, np.asarray(variable))
    if _is_forecast_source(source):
        array = cast(ForecastSource, source)(
            time, lead_time, variables, **_members(member)
        )
        array = _select_labels(array, "time", time, source)
        array = _select_labels(array, "lead_time", lead_time, source)
        return array.sel(variable=variables)

    valid_times = [_offset_times(time, lead) for lead in lead_time]
    fetched: xr.DataArray | None = None
    if len(valid_times) > 1:
        requested = np.concatenate(valid_times)
        # Fetch the valid times of all lead times with one request, so the source
        # can batch its downloads across them. Only when no valid time repeats:
        # repeated labels are separate samples and stay separate requests.
        if len(np.unique(requested)) == len(requested):
            fetched = cast(DataSource, source)(
                cast(TimeArray, requested), variables, **_members(member)
            )
            fetched = _select_labels(fetched, "time", requested, source)

    arrays = []
    for lead, valid_time in zip(lead_time, valid_times):
        if fetched is None:
            array = cast(DataSource, source)(valid_time, variables, **_members(member))
        else:
            array = fetched
        array = _select_labels(array, "time", valid_time, source)
        array = array.sel(variable=variables)
        array = array.expand_dims(
            lead_time=np.array([lead], dtype="timedelta64[ns]"), axis=1
        )
        arrays.append(array.assign_coords(time=time))
    return xr.concat(arrays, "lead_time")


def _source_statistics(source: DataSource | ForecastSource) -> tuple[str, ...]:
    """Discover native reductions from lexicons, including wrapped sources."""
    # Import locally: composites themselves use the fetching helpers in this module.
    from earth2studio.data.composite import _Composite

    if isinstance(source, RegriddedSource):
        return _source_statistics(source.source)
    if isinstance(source, _Composite):
        supported = [_source_statistics(s) for s in source.sources.values()]
        if not supported:
            return ()
        return tuple(m for m in supported[0] if all(m in s for s in supported[1:]))
    return tuple(getattr(getattr(source, "lexicon", None), "TIME_STATISTICS", ()))


def _fetch_dataarray(
    source: DataSource | ForecastSource,
    time: TimeArray,
    variable: VariableArray,
    lead_time: LeadTimeArray,
    member: np.ndarray | None = None,
) -> xr.DataArray:
    native = _source_statistics(source)
    quantities: set[tuple[str, str | None]] = set()
    for label in map(str, variable):
        source_variable, separator, parsed_modifier = label.partition(":")
        if "::" in label:  # Raw GRIB identifiers are not statistic labels.
            source_variable, separator = label, ""
        if not source_variable:
            raise ValueError("Variable name must not be empty")
        modifier = (
            str(time_statistic_metadata(parsed_modifier)["modifier"])
            if separator
            else None
        )
        quantity = (source_variable, modifier)
        if quantity in quantities:
            raise ValueError("Requested variables contain duplicate quantities")
        quantities.add(quantity)

    for _, modifier in quantities:
        if modifier is not None and modifier.partition(":")[0] not in native:
            raise ValueError(
                f"{type(source).__name__} does not support temporal statistic "
                f"'{modifier.partition(':')[0]}'"
            )

    array = _fetch_instantaneous(
        source, time, lead_time, list(map(str, variable)), member
    )
    if member is not None:
        if "ensemble" not in array.dims:
            raise ValueError(
                f"{type(source).__name__} returned no ensemble dimension for "
                f"members {list(member)}"
            )
        array = array.sel(ensemble=member)
        array = array.transpose("ensemble", "time", "lead_time", "variable", ...)
    else:
        array = array.transpose("time", "lead_time", "variable", ...)
    array.attrs = dict(array.attrs)
    output_statistics = {
        name: details
        for name, details in array.attrs.pop(E2S_STATISTICS, {}).items()
        if name in variable
    }
    if output_statistics:
        array.attrs[E2S_STATISTICS] = output_statistics
    return array


def _map_to_target(
    array: xr.DataArray,
    source: DataSource | ForecastSource,
    target_grid: GridDefinition | None,
    regridder: Regridder | None,
) -> xr.DataArray:
    """Bring a fetched field onto ``target_grid``, cautiously when inferring."""
    if regridder is not None:
        if target_grid is not None and not same_geometry(
            regridder.target_grid, target_grid
        ):
            raise ValueError("regridder.target_grid does not match target_grid")
        return regridder(array)
    if target_grid is None:
        return array

    try:
        source_grid = infer_grid(array)
    except ValueError as error:
        raise ValueError(
            f"Cannot determine the grid of fields from {type(source).__name__}; "
            "pass a Regridder built for its grid"
        ) from error
    if same_geometry(source_grid, target_grid):
        return array
    subset = select_subset(array, source_grid, target_grid)
    if subset is not None:
        return subset

    # Never extrapolate automatically: nearest within the source resolution, and
    # raise rather than fill targets beyond the source.
    try:
        built = resolve_regridder(
            source_grid, target_grid, "nearest", max_dist_km="auto", fill_value=None
        )
    except ValueError as error:
        raise ValueError(
            f"Cannot regrid {type(source).__name__} fields automatically: {error}; "
            "pass a Regridder to choose a method and fill"
        ) from error
    logger.info(
        f"Regridding {type(source).__name__} fields from a {source_grid.topology} "
        f"grid {dict(zip(source_grid.dims, source_grid.shape))} to a "
        f"{target_grid.topology} grid "
        f"{dict(zip(target_grid.dims, target_grid.shape))} by nearest neighbor; "
        "pass a Regridder to choose the method and reuse its weights"
    )
    return built(array)


def fetch_data(
    source: DataSource | ForecastSource,
    time: TimeArray,
    variable: VariableArray,
    lead_time: LeadTimeArray = cast(LeadTimeArray, np.array([np.timedelta64(0, "h")])),
    device: torch.device | str = "cpu",
    target_grid: GridDefinition | None = None,
    regridder: Regridder | None = None,
    member: int | str | Sequence[Any] | MemberArray | None = None,
) -> xr.DataArray:
    """Fetch field DataArrays with temporal statistics, optionally regridded.

    Parameters
    ----------
    source : DataSource | ForecastSource
        The data source to fetch from
    time : TimeArray
        Timestamps to return data for (UTC).
    variable : VariableArray
        Variable labels, optionally qualified with a temporal statistic, e.g.
        ``"t2m:mean:24h"``.
    lead_time : LeadTimeArray, optional
        Lead times to fetch for each provided time, by default
        np.array(np.timedelta64(0, "h"))
    device : torch.device | str, optional
        NumPy CPU or CuPy CUDA destination, by default "cpu"
    target_grid : GridDefinition, optional
        Grid to return fields on, such as ``infer_grid(model.input_coords())``, by
        default None, which keeps the source grid. Without ``regridder``, fields
        already on it pass through, exact crops are selected, and otherwise fields
        are regridded by nearest neighbor within the source resolution, raising if
        the target extends beyond the source.
    regridder : Regridder, optional
        Regridder to apply, by default None. It must produce ``target_grid`` when
        both are given.
    member : int | str | Sequence | MemberArray, optional
        Distinct ensemble member label or labels to fetch, in the source's own
        labeling, by default None, which returns the member the source was built
        with. Only ensemble sources, those taking a ``member`` keyword (see
        :class:`~earth2studio.data.EnsembleDataSource`), accept it.

    Returns
    -------
    xr.DataArray
        Field values with dimensions [time, lead_time, variable, ...], auxiliary
        coordinates, actual grid metadata and normalized temporal statistics. The
        field is on the source grid unless regridded. With ``member``, a leading
        ``ensemble`` dimension holds the requested members in order. Floating point
        fields are always returned as float32, regardless of the source's dtype.

    Note
    ----
    Temporal statistics require native source support. The source chooses its
    sampling and computes the reduction; unsupported methods raise ``ValueError``.
    Windows exclude their left endpoint and include their right endpoint.
    Sources may return NumPy- or CuPy-backed fields. Temporal reductions run on
    that backing; the result then moves to ``device`` only if it is not already
    there, and regridding runs last, on ``device``. Regridding automatically
    constructs a regridder on every call; pass a
    :class:`~earth2studio.grids.Regridder` to choose the method and reuse it.
    """
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("fetch_data supports only CPU and CUDA devices")
    time = cast(TimeArray, np.asarray(time))
    lead_time = cast(LeadTimeArray, np.asarray(lead_time))
    variable = cast(VariableArray, np.asarray(variable))
    for name, values, kind in (("time", time, "M"), ("lead_time", lead_time, "m")):
        if (
            values.ndim != 1
            or not values.size
            or values.dtype.kind != kind
            or np.isnat(values).any()
        ):
            raise ValueError(
                f"{name} must be a nonempty 1D {'datetime' if kind == 'M' else 'timedelta'} array without NaT"
            )
    if variable.ndim != 1 or not variable.size:
        raise ValueError("variable must be a nonempty 1D array")
    members = prep_member_inputs(member)
    if members is not None:
        if not members.size:
            raise ValueError("member must name at least one member")
        if len(np.unique(members)) != members.size:
            raise ValueError("member must not repeat members")
        if not _is_ensemble_source(source):
            raise ValueError(
                f"{type(source).__name__} does not select ensemble members; "
                "only sources taking a member keyword accept member"
            )
    lead_time = lead_time.astype("timedelta64[ns]")
    da = _fetch_dataarray(source, time, variable, lead_time, members)
    for key in (E2S_KIND, E2S_SCHEMA_VERSION, E2S_DYNAMIC_DIMS):
        da.attrs.pop(key, None)
    # Models consume float32 fields; sources may build float64 (e.g. bare np.empty)
    if da.dtype.kind == "f" and da.dtype != np.float32:
        da = da.astype(np.float32)
    if device.type == "cuda":
        if cp is None:
            raise ImportError("cupy is required for CUDA DataArrays")
        with cp.cuda.Device(
            device.index if device.index is not None else cp.cuda.Device().id
        ):
            da = da.copy(data=cp.asarray(da.data))
    elif cp is not None and isinstance(da.data, cp.ndarray):
        da = da.copy(data=cp.asnumpy(da.data))
    else:
        da = da.copy(data=np.asarray(da.data))
    return _map_to_target(da, source, target_grid, regridder)


def fetch_dataframe(
    source: DataFrameSource | ForecastFrameSource,
    time: TimeArray,
    variable: VariableArray,
    fields: FieldArray | None = None,
    lead_time: LeadTimeArray = np.array([np.timedelta64(0, "h")]),
    device: torch.device = "cpu",
) -> pd.DataFrame | cudf.DataFrame:
    """Utility function to fetch data frames from particular sources

    Parameters
    ----------
    source : DataFrameSource | ForecastFrameSource
        The data source to fetch from
    time : TimeArray
        Timestamps to return data for (UTC).
    variable : VariableArray
        Strings or list of strings that refer to variables to return
    fields : FieldArray | None
        Array of strings indicating which fields to return in data frame, if None all
        possible fields will be returned, by default None
    lead_time : LeadTimeArray, optional
        Lead times to fetch for each provided time, by default
        np.array(np.timedelta64(0, "h"))
    device : torch.device, optional
        Torch device to load data tensor to, by default "cpu"

    Returns
    -------
    pd.DataFrame | cudf.DataFrame
        Pandas dataframe if device is CPU, cudf DataFrame if device is CUDA
    """
    sig = signature(source.__call__)

    if "lead_time" in sig.parameters:
        # Working with a ForecastFrameSource
        df = source(time, lead_time, variable, fields=fields)  # type: ignore
    else:
        # Combine all adjusted times and get unique values using broadcasting
        all_times = (time[:, None] + lead_time).flatten()
        unique_times = np.unique(all_times)
        df = source(unique_times, variable, fields=fields)  # type: ignore
    # Add request meta-data
    df.attrs.update(request_time=time, request_lead_time=lead_time)

    # Convert to appropriate format based on device
    device = torch.device(device)
    if device.type == "cuda":
        if cudf is None:
            raise ImportError(
                "cudf is required for CUDA device. Install with: pip install cudf"
            )
        # Adapt Arrow extension types that cuDF cannot ingest from pandas.
        compatible = {}
        for name, dtype in df.dtypes.items():
            if not isinstance(dtype, pd.ArrowDtype):
                continue
            arrow_dtype = dtype.pyarrow_dtype
            if pa.types.is_fixed_size_list(arrow_dtype):
                # Preserve channel order with variable-size list offsets.
                compatible[name] = df[name].astype(
                    pd.ArrowDtype(pa.list_(arrow_dtype.value_type))
                )
            elif pa.types.is_dictionary(arrow_dtype):
                # Decode low-cardinality strings before pandas-to-cuDF conversion.
                compatible[name] = df[name].astype(
                    pd.ArrowDtype(arrow_dtype.value_type)
                )
        with cp.cuda.Device(device.index):
            result = cudf.from_pandas(df.assign(**compatible) if compatible else df)
            result.attrs = df.attrs
        return result
    else:
        return df


class RegriddedSource:
    """Data or forecast source whose fields are regridded onto a target grid.

    Composes a source with a :class:`~earth2studio.grids.Regridder` so the pair
    stands in for the source wherever a ``DataSource`` or ``ForecastSource`` is
    accepted, for example as a model's recommended source for a slot on another
    grid. Requests pass through unchanged; only the spatial dimensions of the
    result are mapped.

    Parameters
    ----------
    source : DataSource | ForecastSource
        Source to wrap, whose native grid is the regridder's ``source_grid``.
    regridder : Regridder
        Regridder applied to fetched fields, on whatever backing and device the
        source returns them.
    """

    def __init__(
        self, source: DataSource | ForecastSource, regridder: Regridder
    ) -> None:
        if not isinstance(regridder, Regridder):
            raise TypeError("regridder must implement the Regridder protocol")
        self.source = source
        self.regridder = regridder

    @property
    def is_forecast(self) -> bool:
        """Whether the wrapped source is a forecast source."""
        return _is_forecast_source(self.source)

    @property
    def is_ensemble(self) -> bool:
        """Whether the wrapped source selects ensemble members."""
        return _is_ensemble_source(self.source)

    @property
    def device(self) -> torch.device:
        """Device the wrapped source returns fields on."""
        return torch.device(getattr(self.source, "device", "cpu"))

    # Requests are forwarded as given, so one wrapper serves both source protocols:
    # ``(time, variable)`` for a DataSource, ``(time, lead_time, variable)`` for a
    # ForecastSource.

    def __call__(self, *args: Any, **kwargs: Any) -> xr.DataArray:
        """Fetch from the wrapped source and regrid the result.

        Parameters
        ----------
        *args, **kwargs : Any
            Request arguments of the wrapped source.

        Returns
        -------
        xr.DataArray
            Source field on the regridder's ``target_grid``.
        """
        return self.regridder(self.source(*args, **kwargs))

    async def fetch(self, *args: Any, **kwargs: Any) -> xr.DataArray:
        """Asynchronously fetch from the wrapped source and regrid the result.

        Parameters
        ----------
        *args, **kwargs : Any
            Request arguments of the wrapped source.

        Returns
        -------
        xr.DataArray
            Source field on the regridder's ``target_grid``.

        Raises
        ------
        AttributeError
            If the wrapped source does not support async fetch.
        """
        if not hasattr(self.source, "fetch"):
            raise AttributeError(
                f"Wrapped source {type(self.source).__name__} does not support "
                "async fetch"
            )
        return self.regridder(await self.source.fetch(*args, **kwargs))


_FrameRequest = tuple[DataFrameSource | ForecastFrameSource, Mapping[str, Any]]


@overload
def fetch_dataframes(
    requests: Mapping[str, _FrameRequest],
    time: TimeArray,
    lead_time: LeadTimeArray = ...,
    device: torch.device = ...,
) -> dict[str, pd.DataFrame | cudf.DataFrame]: ...


@overload
def fetch_dataframes(
    requests: Sequence[_FrameRequest],
    time: TimeArray,
    lead_time: LeadTimeArray = ...,
    device: torch.device = ...,
) -> list[pd.DataFrame | cudf.DataFrame]: ...


def fetch_dataframes(
    requests: Mapping[str, _FrameRequest] | Sequence[_FrameRequest],
    time: TimeArray,
    lead_time: LeadTimeArray = np.array([np.timedelta64(0, "h")]),
    device: torch.device = "cpu",
) -> dict[str, pd.DataFrame | cudf.DataFrame] | list[pd.DataFrame | cudf.DataFrame]:
    """Fetch several DataFrame requests concurrently with :func:`fetch_dataframe`

    Each request is a source and a schema such as a model's ``input_coords`` entry:
    ``schema["variable"]`` lists the variables to request and the schema's other
    keys are the fields to return.

    Parameters
    ----------
    requests : Mapping[str, tuple[source, schema]] | Sequence[tuple[source, schema]]
        Request name -> (source, schema), or a sequence of (source, schema) pairs,
        e.g. ``list(zip(sources, model.input_coords()))``
    time : TimeArray
        Timestamps to return data for (UTC).
    lead_time : LeadTimeArray, optional
        Lead times to fetch for each provided time, by default
        np.array(np.timedelta64(0, "h"))
    device : torch.device, optional
        Torch device to load data to, by default "cpu"

    Returns
    -------
    dict[str, pd.DataFrame | cudf.DataFrame] | list[pd.DataFrame | cudf.DataFrame]
        Request name -> DataFrame for a mapping, or the DataFrames in request order
        for a sequence, each with ``request_time`` in its ``attrs``
    """
    pairs = list(requests.values() if isinstance(requests, Mapping) else requests)

    def fetch(request: _FrameRequest) -> pd.DataFrame | cudf.DataFrame:
        source, schema = request
        return fetch_dataframe(
            source,
            time,
            np.array(schema["variable"]),
            fields=[column for column in schema if column != "variable"],
            lead_time=lead_time,
            device=device,
        )

    with ThreadPoolExecutor(max(1, len(pairs))) as pool:
        frames = list(pool.map(fetch, pairs))
    if isinstance(requests, Mapping):
        return dict(zip(requests, frames))
    return frames


def prep_data_array(
    da: xr.DataArray,
    device: torch.device = "cpu",
    interp_to: CoordSystem | None = None,
    interp_method: str = "nearest",
) -> tuple[torch.Tensor, CoordSystem]:
    """Prepares a data array from a data source for inference workflows by converting
    the data array to a torch tensor and the coordinate system to an OrderedDict.

    If desired, xarray interpolation/regridding in the spatial domain can be used
    by passing a target coordinate system via the optional `interp_to` argument.

    Parameters
    ----------
    da : xr.DataArray
        Input data array
    device : torch.device, optional
        Torch devive to load data tensor to, by default "cpu"
    interp_to : CoordSystem, optional
        If provided, the fetched data will be interpolated to the coordinates
        specified by lat/lon arrays in this CoordSystem
    interp_method : str
        Interpolation method to use with xarray (by default 'nearest')

    Returns
    -------
    tuple[torch.Tensor, CoordSystem]
        Tuple containing output tensor and coordinate OrderedDict
    """

    # Initialize the output CoordSystem
    out_coords = OrderedDict()
    for dim in da.coords.dims:
        if dim in da.coords:
            out_coords[dim] = np.array(da.coords[dim])

    # Fetch data and regrid if necessary
    if interp_to is not None:
        if len(interp_to["_lat"].shape) != len(interp_to["_lon"].shape):
            raise ValueError(
                "Discrepancy in interpolation coordinates: latitude has different number of dims than longitude"
            )

        if "lat" not in da.dims:
            # Data source uses curvilinear coordinates
            if interp_method != "linear":
                raise ValueError(
                    "fetch_data does not support interpolation methods other than linear when data source has a curvilinear grid"
                )
            interp = LatLonInterpolation(
                lat_in=da["_lat"].values,
                lon_in=da["_lon"].values,
                lat_out=interp_to["_lat"],
                lon_out=interp_to["_lon"],
            ).to(device)
            data = torch.Tensor(da.values).to(device)
            out = interp(data)

            # The native curvilinear dims are replaced by the target grid
            for dim in da["_lat"].dims:
                out_coords.pop(dim, None)
        else:
            if len(interp_to["_lat"].shape) > 1 or len(interp_to["_lon"].shape) > 1:
                # Target grid uses curvilinear coordinates: define internal dims y, x
                target_lat = xr.DataArray(interp_to["_lat"], dims=["y", "x"])
                target_lon = xr.DataArray(interp_to["_lon"], dims=["y", "x"])
            else:
                target_lat = xr.DataArray(interp_to["_lat"], dims=["_lat"])
                target_lon = xr.DataArray(interp_to["_lon"], dims=["_lon"])

            da = da.interp(
                lat=target_lat,
                lon=target_lon,
                method=interp_method,
            )

            out = torch.Tensor(da.values).to(device)

        out_coords["_lat"] = interp_to["_lat"]
        out_coords["_lon"] = interp_to["_lon"]

    else:
        out = torch.Tensor(da.values).to(device)
        if "lat" in da.coords and "lat" not in da.coords.dims:
            # Curvilinear grid case: lat/lon coords are 2D arrays, not in dims
            out_coords["lat"] = da.coords["lat"].values
            out_coords["lon"] = da.coords["lon"].values
        else:
            for dim in da.coords.dims:
                if dim not in ["time", "lead_time", "variable"]:
                    out_coords[dim] = np.array(da.coords[dim])

    return out, out_coords


def ensure_utc(time: datetime) -> datetime:
    """Normalize a datetime to naive UTC.

    If timezone-aware, convert to UTC then strip tzinfo.
    If naive, assume UTC and return unchanged.

    Parameters
    ----------
    time : datetime
        Input datetime (naive or tz-aware)

    Returns
    -------
    datetime
        Naive datetime in UTC
    """
    if time.tzinfo is not None:
        time = time.astimezone(timezone.utc).replace(tzinfo=None)
    return time


def prep_data_inputs(
    time: datetime | list[datetime] | np.datetime64 | TimeArray,
    variable: str | list[str] | VariableArray,
) -> tuple[list[datetime], list[str]]:
    """Simple method to pre-process data source inputs into a common form

    Parameters
    ----------
    time : datetime | list[datetime] | np.datetime64 | TimeArray
        Datetime, list of datetimes or array of np.datetime64 to fetch (UTC)
    variable : str | list[str] | VariableArray
        String, list of strings or array of strings that refer to variables

    Returns
    -------
    tuple[list[datetime], list[str]]
        Time and variable lists (times normalized to naive UTC)
    """

    def _to_datetime(t: datetime | np.datetime64 | pd.Timestamp) -> datetime:
        """Convert a single time value to a datetime object."""
        if isinstance(t, np.datetime64):
            return pd.Timestamp(t).to_pydatetime()
        if isinstance(t, pd.Timestamp):
            return t.to_pydatetime()
        return t

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(variable, np.ndarray):
        variable = variable.astype(str).tolist()

    if isinstance(time, (datetime, np.datetime64, pd.Timestamp)):
        time = [ensure_utc(_to_datetime(time))]

    elif isinstance(time, np.ndarray):  # np.datetime64 -> datetime
        time = [ensure_utc(t) for t in timearray_to_datetime(time)]

    elif isinstance(time, list):
        time = [ensure_utc(_to_datetime(t)) for t in time]

    return time, variable


def prep_forecast_inputs(
    time: datetime | list[datetime] | TimeArray,
    lead_time: timedelta | list[timedelta] | LeadTimeArray,
    variable: str | list[str] | VariableArray,
) -> tuple[list[datetime], list[timedelta], list[str]]:
    """Simple method to pre-process forecast source inputs into a common form

    Parameters
    ----------
    time : datetime | list[datetime] | TimeArray
        Datetime, list of datetimes or array of np.datetime64 to fetch
    lead_time: timedelta | list[timedelta], LeadTimeArray
        Timedelta, list of timedeltas or array of np.timedelta to fetch
    variable : str | list[str] | VariableArray
        String, list of strings or array of strings that refer to variables

    Returns
    -------
    tuple[list[datetime], list[timedelta], list[str]]
        Time, lead time, and variable lists
    """
    if isinstance(lead_time, timedelta):
        lead_time = [lead_time]

    if isinstance(lead_time, np.ndarray):  # np.timedelta64 -> timedelta
        lead_time = leadtimearray_to_timedelta(lead_time)

    time, variable = prep_data_inputs(time, variable)

    return time, lead_time, variable


def prep_member_inputs(
    member: int | str | Sequence[Any] | MemberArray | None,
) -> MemberArray | None:
    """Normalize an ensemble source's ``member`` input to a 1D array of labels.

    Parameters
    ----------
    member : int | str | Sequence | MemberArray | None
        Member label, sequence of labels or array of labels, or None.

    Returns
    -------
    MemberArray | None
        1D array of member labels in request order, or None when ``member`` is
        None.
    """
    if member is None:
        return None
    members = np.asarray(member)
    if members.ndim > 1:
        raise ValueError("member must be a label or a 1D sequence of labels")
    return np.atleast_1d(members)


def datasource_to_file(
    file_name: str,
    source: DataSource,
    time: list[str] | list[datetime] | TimeArray,
    variable: VariableArray,
    lead_time: LeadTimeArray = np.array([np.timedelta64(0, "h")]),
    backend: Literal["netcdf", "zarr"] = "netcdf",
    chunks: dict[str, int] = {"variable": 1},
    dtype: np.dtype | None = None,
    backend_kwargs: dict[str, Any] = {},
) -> None:
    """Utility function that can be used for building a local data store needed
    for an inference request. This file can then be used with the
    :py:class:`earth2studio.data.DataArrayFile` data source to load data from file.
    This is useful when multiple runs of the same input data is needed.

    Parameters
    ----------
    file_name : str
        File name of output NetCDF
    source : DataSource
        The original data source to fetch from
    time : list[str] | list[datetime] | list[np.datetime64]
        List of time strings, datetimes or np.datetime64 (UTC)
    variable : VariableArray
        Strings or list of strings that refer to variables to return
    lead_time : LeadTimeArray, optional
        Lead times to fetch for each provided time, by default
        np.array(np.timedelta64(0, "h"))
    backend : Literal["netcdf", "zarr"], optional
        Storage backend to save output file as, by default "netcdf"
    chunks : dict[str, int], optional
        Chunk sizes along each dimension, by default {"variable": 1}
    dtype : np.dtype, optional
        Data type for storing data
    backend_kwargs : dict[str, Any], optional
        Dictionary of keyword arguments forwarded to the underlying
        ``xarray.DataArray.to_netcdf`` / ``xarray.DataArray.to_zarr``
        call depending on the selected backend.
    """
    if isinstance(time, datetime):
        time = [time]

    time = to_time_array(time)

    # Spot check the write location is okay before pull
    testfile = tempfile.TemporaryFile(dir=Path(file_name).parent.resolve())
    testfile.close()

    # Compile all times, offsetting only the requested times by each lead
    adjust_times = [_offset_times(time, lead) for lead in lead_time]
    time = np.unique(np.concatenate([time, *adjust_times], axis=0))

    # Fetch
    da = source(time, variable)
    da = da.assign_coords(time=time)
    da = da.chunk(chunks=chunks)

    if dtype is not None:
        da = da.astype(dtype=dtype)

    match backend:
        case "netcdf":
            da.to_netcdf(file_name, **backend_kwargs)
        case "zarr":
            da.to_zarr(file_name, **backend_kwargs)
        case _:
            raise ValueError(f"Unsupported backend {backend}")


def datasource_cache_root() -> str:
    """Returns the root directory for data sources"""
    default_cache = os.path.join(os.path.expanduser("~"), ".cache", "earth2studio")
    default_cache = os.environ.get("EARTH2STUDIO_CACHE", default_cache)
    default_cache = os.environ.get("EARTH2STUDIO_DATA_CACHE", default_cache)

    try:
        os.makedirs(default_cache, exist_ok=True)
    except OSError as e:
        logger.error(
            f"Failed to create cache folder {default_cache}, check permissions"
        )
        raise e

    return default_cache


def datasource_cache_dir(subdir: str, persistent: bool, tmp_hash: str | None) -> str:
    """Return (and create) a data-source-specific cache directory.

    Provides the standard cache-location logic used by all observation data
    sources: ``<root>/<subdir>`` for persistent caches, or
    ``<root>/<subdir>/tmp_<subdir>_<hash>`` for ephemeral per-instance caches.

    Parameters
    ----------
    subdir : str
        Source-specific subdirectory name (e.g. ``"nnja"``, ``"gdas_prepbufr"``).
    persistent : bool
        When True the directory is shared across runs (warm cache).  When
        False a unique temp subdirectory is used.
    tmp_hash : str | None
        Per-instance identifier for the temp subdirectory.  When *persistent*
        is False and this is None, a random hash is generated.  Ignored when
        *persistent* is True.

    Returns
    -------
    str
        Absolute path to the cache directory (already created).
    """
    cache_location = os.path.join(datasource_cache_root(), subdir)
    if not persistent:
        if tmp_hash is None:
            tmp_hash = uuid.uuid4().hex[:8]
        cache_location = os.path.join(cache_location, f"tmp_{subdir}_{tmp_hash}")
    os.makedirs(cache_location, exist_ok=True)
    return cache_location


class _CleanupAfterLastCall:
    """Context manager around a data source call that runs ``source.cleanup()`` when
    the last of any overlapping calls exits, so concurrent calls on one source instance
    never delete files another call still reads."""

    def __init__(self, source: Any) -> None:
        self._source = source
        self._lock = threading.Lock()
        self._active = 0

    def __enter__(self) -> None:
        with self._lock:
            self._active += 1

    def __exit__(self, *exc_info: object) -> None:
        with self._lock:
            self._active -= 1
            if self._active == 0:
                self._source.cleanup()


# =============================================================================
# Async Utilities for Data Sources
# =============================================================================
# These utilities provide standardized patterns for async data fetching with
# proper error handling, concurrency control, and resource cleanup.
# IMPORTANT: Pure async operations are ALWAYS preferred over asyncio.to_thread.
# Only use to_thread as a last resort when no async alternative exists.
# =============================================================================


def _sync_async(
    coro: Any,
    *args: Any,
    timeout: float | None = None,
    **kwargs: Any,
) -> Any:
    """Run an async function synchronously using fsspec's background IO loop.

    This works from any calling context -- scripts, Jupyter notebooks with a
    running event loop, or existing async contexts -- because it dispatches
    to fsspec's dedicated background IO thread rather than nesting into the
    caller's loop.

    Parameters
    ----------
    coro : coroutine function or coroutine
        Async callable (or already-awaitable coroutine) to execute.
    *args : Any
        Positional arguments forwarded to coro (if callable).
    timeout : float | None, optional
        Timeout in seconds, by default None (no timeout).
    **kwargs : Any
        Keyword arguments forwarded to coro (if callable).

    Returns
    -------
    Any
        The return value of the coroutine.
    """
    loop = fsspec.asyn.get_loop()
    return fsspec.asyn.sync(loop, coro, *args, timeout=timeout, **kwargs)


async def async_retry(
    coro_func: Callable[..., Any],
    *args: Any,
    retries: int = 3,
    backoff: float = 1.0,
    task_timeout: float | None = None,
    exceptions: tuple[type[BaseException], ...] = (OSError, TimeoutError),
    no_retry: tuple[type[BaseException], ...] = (),
    **kwargs: Any,
) -> Any:
    """Retry an async callable with exponential backoff and jitter.

    Parameters
    ----------
    coro_func : Callable[..., Awaitable[T]]
        Async function to call
    *args : Any
        Positional arguments for coro_func
    retries : int, optional
        Maximum number of retry attempts, by default 3
    backoff : float, optional
        Base delay in seconds (doubled each retry), by default 1.0
    task_timeout : float | None, optional
        Timeout in seconds for each attempt, by default None (no timeout)
    exceptions : tuple, optional
        Exception types to catch and retry on. Should be scoped to transient
        I/O errors (OSError, IOError, TimeoutError, ConnectionError), not
        broad Exception which would mask programming errors.
    no_retry : tuple, optional
        Exception types to re-raise immediately even when they subclass an
        entry in ``exceptions``, for permanent failures that would otherwise
        be retried uselessly (e.g. FileNotFoundError under OSError), by
        default ()
    **kwargs : Any
        Keyword arguments for coro_func

    Returns
    -------
    T
        Return value of coro_func

    Raises
    ------
    Exception
        The last exception if all retries are exhausted
    asyncio.TimeoutError
        If task_timeout is exceeded on the final attempt
    """
    last_exc: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            coro = coro_func(*args, **kwargs)
            if task_timeout is not None:
                return await asyncio.wait_for(coro, timeout=task_timeout)
            return await coro
        except asyncio.TimeoutError:
            # Always re-raise TimeoutError - don't mask it
            if attempt >= retries:
                raise
            last_exc = asyncio.TimeoutError(
                f"Attempt {attempt + 1}/{retries + 1} timed out after {task_timeout}s"
            )
        except no_retry:
            # Permanent failures: retrying cannot succeed
            raise
        except exceptions as e:
            last_exc = e
        if attempt < retries:
            delay = backoff * (2**attempt) + random.uniform(0, 0.5)
            logger.warning(
                f"Retry {attempt + 1}/{retries} after error: {last_exc}. "
                f"Waiting {delay:.1f}s"
            )
            await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]


@asynccontextmanager
async def managed_session(fs: Any) -> Any:
    """Context manager for fsspec async sessions.

    Ensures the aiohttp session is properly closed even if an exception or
    timeout occurs during fetching. Use this instead of bare set_session/close
    to prevent session leaks.

    Parameters
    ----------
    fs : Any
        An fsspec filesystem instance (s3fs, gcsfs, etc.)

    Yields
    ------
    Any
        The aiohttp client session (or None for non-session fs)

    Example
    -------
    ```python
    async with managed_session(self.fs) as session:
        # fetch data here - session will be closed even on error
        await gather_with_concurrency(coros, ...)
    ```
    """
    session = None
    try:
        if hasattr(fs, "set_session"):
            session = await fs.set_session()
        yield session
    finally:
        if session is not None:
            await session.close()
            # Reset fs._session so the next managed_session call creates a
            # fresh aiohttp client (fsspec ≥ 2026 removed the refresh= kwarg).
            if hasattr(fs, "_session"):
                fs._session = None


async def gather_with_concurrency(
    coros: list[Any],
    max_workers: int = 16,
    task_timeout: float | None = None,
    desc: str = "Fetching",
    verbose: bool = False,
) -> list[Any]:
    """Run coroutines with bounded concurrency and progress bar.

    This prevents resource exhaustion (connections, memory) when fetching
    hundreds of items by limiting concurrent tasks via an asyncio.Semaphore.

    Parameters
    ----------
    coros : list[Coroutine]
        Coroutines to execute
    max_workers : int, optional
        Maximum concurrent tasks (semaphore bound), by default 16.
        This limits how many coroutines run simultaneously, NOT thread pool size.
    task_timeout : float | None, optional
        Timeout in seconds for each individual task, by default None.
        If a task exceeds this timeout, it raises asyncio.TimeoutError.
    desc : str, optional
        Progress bar description
    verbose : bool, optional
        Show the progress bar, by default False.

    Returns
    -------
    list[Any]
        Results from all coroutines in the same order as input

    Raises
    ------
    asyncio.TimeoutError
        If any task exceeds task_timeout
    Exception
        Any exception raised by a coroutine is propagated
    """
    semaphore = asyncio.Semaphore(max_workers)

    async def _bounded(coro: Any) -> Any:
        async with semaphore:
            if task_timeout is not None:
                return await asyncio.wait_for(coro, timeout=task_timeout)
            return await coro

    bounded = [_bounded(c) for c in coros]
    return await tqdm.gather(*bounded, desc=desc, disable=not verbose)


async def cancellable_to_thread(
    func: Callable[..., T],
    *args: Any,
    timeout: float = 30.0,
    **kwargs: Any,
) -> T:
    """Run a blocking function in a thread, limiting how long the caller waits.

    WARNING: This should be a LAST RESORT. Pure async operations are ALWAYS
    preferred because:
    1. Threads cannot be forcibly cancelled in Python - when timeout fires,
       the coroutine is abandoned but the thread continues running
    2. This causes issues with pytest --timeout where tests hang
    3. Thread pool exhaustion can occur with many concurrent tasks

    PREFER these async alternatives:
    - fs._cat_file() for byte-range reads from s3fs/gcsfs
    - async zarr for zarr stores
    - httpx.AsyncClient for HTTP requests
    - aiofiles for file I/O

    Only use this for unavoidably synchronous operations like:
    - pygrib GRIB parsing (no async alternative)
    - Legacy libraries without async support

    Parameters
    ----------
    func : Callable[..., T]
        Blocking function to run in thread
    *args : Any
        Positional arguments for func
    timeout : float, optional
        Timeout in seconds, by default 30.0. After timeout, the coroutine
        raises TimeoutError but the thread continues (cannot be killed).
    **kwargs : Any
        Keyword arguments for func

    Returns
    -------
    T
        Return value of func

    Raises
    ------
    asyncio.TimeoutError
        If the operation exceeds timeout. Note: the underlying thread
        continues running - it cannot be force-killed in Python.
    """
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(func, *args, **kwargs),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning(
            f"Blocking operation {func.__name__} timed out after {timeout}s. "
            "Note: underlying thread may still be running."
        )
        raise


async def gather_settled(*aws: Awaitable[Any]) -> list[Any]:
    """Awaits all awaitables to completion, then raises the first failure.

    Unlike a plain ``asyncio.gather``, no awaitable is left running in the
    background when another one fails, so work that did succeed (e.g. files
    written to a cache) is complete before the error reaches the caller.

    Parameters
    ----------
    *aws : Awaitable[Any]
        Awaitables to run concurrently

    Returns
    -------
    list[Any]
        Results in the order of the awaitables

    Raises
    ------
    BaseException
        The first exception, in the order of the awaitables, if any failed
    """
    results = await asyncio.gather(*aws, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


def resolve_async_workers(
    async_workers: int | None, n_tasks: int, cap: int = 64
) -> int:
    """Resolves the concurrent download worker count for a data source.

    When ``async_workers`` is None (the default for obstore-backed sources),
    concurrency autoscales to the number of pending download tasks, bounded by
    ``cap`` to keep request bursts against public endpoints reasonable. An
    explicit ``async_workers`` value is always honored as-is.

    Parameters
    ----------
    async_workers : int | None
        User-provided worker count, or None to autoscale
    n_tasks : int
        Number of pending download tasks
    cap : int, optional
        Upper bound applied when autoscaling, by default 64

    Returns
    -------
    int
        Number of concurrent workers to use (at least 1)
    """
    if async_workers is not None:
        return async_workers
    return max(1, min(n_tasks, cap))


def decode_grib_message(grib_file: str, message_index: int = 1) -> np.ndarray:
    """Decode one message from a local grib file into a numpy array.

    Shared by the GRIB byte-range data sources (GFS, HRRR, GEFS, CFS), which
    cache single-message (or few-submessage) slices to disk. Sync and
    module-level so callers can dispatch it via ``cancellable_to_thread`` and
    patch it in offline tests. Uses pygrib, which is faster and lower memory
    than xarray/cfgrib for single-message slices.

    Parameters
    ----------
    grib_file : str
        Path to local grib file.
    message_index : int, optional
        1-based pygrib message index to extract, by default 1. Byte-range
        slices hold a single message; vector wind packings (e.g. CFS
        `UGRD`/`VGRD` siblings) hold multiple submessages.

    Returns
    -------
    np.ndarray
        Decoded 2-D field values.
    """
    # Local import keeps pygrib (a heavy C extension) out of the import path
    # of data sources that do not read grib.
    import pygrib

    try:
        grbs = pygrib.open(grib_file)
    except Exception:
        logger.error(f"Failed to open grib file {grib_file}")
        raise
    try:
        return np.asarray(grbs[message_index].values)
    except Exception:
        logger.error(f"Failed to read grib file {grib_file} at message {message_index}")
        raise
    finally:
        grbs.close()


class AsyncReadableStore(
    obspec.GetAsync, obspec.GetRangeAsync, obspec.HeadAsync, Protocol
):
    """obspec capabilities required by the async byte-range read helpers.

    Any obspec-conforming store (obstore stores included) satisfies this
    structurally; tests can pass a plain fake object instead of patching
    obstore internals.
    """


class AsyncListableStore(AsyncReadableStore, obspec.ListAsync, Protocol):
    """Read + list obspec capabilities required by listing data sources
    (e.g. GOES / GOES GLM hour-directory discovery)."""


async def obstore_list_prefix(
    store: AsyncListableStore,
    prefix: str,
    cache: dict[str, list[str]] | None = None,
    cacheable: bool = True,
) -> list[str]:
    """Lists object keys under a prefix, optionally memoizing per prefix.

    The list stream is consumed asynchronously so LIST round-trips don't block
    the event loop while downloads are in flight. Callers with directory-style
    layouts (e.g. per-hour satellite archives) pass a per-instance ``cache``
    dict so repeated fetches over the same prefix issue a single LIST request;
    pass ``cacheable=False`` for prefixes that are still being filled (e.g. the
    current hour) so the cache is bypassed entirely and they are re-listed on
    every call.

    Parameters
    ----------
    store : AsyncListableStore
        obspec-conforming store to list (e.g. an obstore store)
    prefix : str
        Key prefix to list (bucket-relative)
    cache : dict[str, list[str]] | None, optional
        Memoization dict keyed by prefix; by default None (no memoization)
    cacheable : bool, optional
        Whether the result may be read from or stored in ``cache``, by
        default True

    Returns
    -------
    list[str]
        Object keys (bucket-relative paths) under the prefix
    """
    if cache is not None and cacheable and prefix in cache:
        return cache[prefix]
    paths = [
        entry["path"]
        async for chunk in store.list_async(prefix=prefix)
        for entry in chunk
    ]
    if cache is not None and cacheable:
        cache[prefix] = paths
    return paths


def obstore_store_from_url(
    url: str,
    anonymous: bool = True,
    max_pool_connections: int = 24,
    **store_kwargs: Any,
) -> obstore.store.ObjectStore:
    """Creates an obstore ObjectStore from a URL for byte-range object reads.

    Serves as the shared store factory for GRIB `.idx` + byte-range data
    sources. Supports ``s3://`` (anonymous access injects
    ``skip_signature=True`` and a ``us-east-1`` region default), ``gs://``
    (anonymous access injects ``skip_signature=True``) and ``http(s)://``
    URLs via :func:`obstore.store.from_url`.

    Parameters
    ----------
    url : str
        Store URL, e.g. ``s3://noaa-gfs-bdp-pds``
    anonymous : bool, optional
        Use unsigned/anonymous requests for s3/gs stores, by default True
    max_pool_connections : int, optional
        Maximum idle connections kept per host, should match the fetch
        concurrency of the caller, by default 24
    **store_kwargs : Any
        Additional store configuration forwarded to
        :func:`obstore.store.from_url`, overriding the defaults above

    Returns
    -------
    obstore.store.ObjectStore
        Configured object store
    """
    kwargs: dict[str, Any] = {
        "client_options": {"pool_max_idle_per_host": str(max_pool_connections)},
    }
    if anonymous and url.startswith(("s3://", "gs://")):
        kwargs["skip_signature"] = True
    if url.startswith("s3://"):
        kwargs["region"] = "us-east-1"
    kwargs.update(store_kwargs)
    return obstore.store.from_url(url, **kwargs)


async def obstore_read_range(
    store: AsyncReadableStore,
    key: str,
    byte_offset: int = 0,
    byte_length: int | None = None,
) -> bytes:
    """Reads a byte range (or the remainder / whole) of an object via obstore.

    Behavior by argument combination:

    - ``byte_length`` set: ranged read of exactly ``byte_length`` bytes
      starting at ``byte_offset``
    - ``byte_length`` is None and ``byte_offset`` is 0: whole-object read
      (e.g. GRIB ``.idx`` files)
    - ``byte_length`` is None and ``byte_offset`` > 0: read from offset to the
      end of the object (size resolved with a head request)

    Parameters
    ----------
    store : AsyncReadableStore
        obspec-conforming store to read from (e.g. an obstore store)
    key : str
        Object key (bucket-relative path)
    byte_offset : int, optional
        Start byte, by default 0
    byte_length : int | None, optional
        Number of bytes to read, by default None (read to end)

    Returns
    -------
    bytes
        The requested bytes

    Raises
    ------
    FileNotFoundError
        If the object does not exist. obstore's ``NotFoundError`` subclasses
        plain ``Exception``, so it is translated here to keep callers'
        existing ``except FileNotFoundError`` handling working.
    """
    try:
        if byte_length is not None:
            data = await store.get_range_async(
                key, start=byte_offset, length=byte_length
            )
        elif byte_offset == 0:
            resp = await store.get_async(key)
            data = await resp.buffer_async()
        else:
            meta = await store.head_async(key)
            data = await store.get_range_async(
                key, start=byte_offset, end=int(meta["size"])
            )
    except (FileNotFoundError, obs.exceptions.NotFoundError):
        raise FileNotFoundError(f"Object {key} not found in store")
    return bytes(data)


def atomic_write_bytes(path: str | os.PathLike, data: bytes | memoryview) -> None:
    """Writes bytes to a file atomically via a same-directory temp file.

    Readers never observe a partially written file: content is written to a
    unique temporary file in the destination directory and published with an
    atomic ``os.replace``. Concurrent writers of the same path are safe (the
    last writer wins with complete content), and interrupted writes leave the
    destination untouched.

    Parameters
    ----------
    path : str | os.PathLike
        Destination file path
    data : bytes | memoryview
        Content to write
    """
    path = os.fspath(path)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


# Defaults for chunked whole-object reads. 1 MiB chunks with 8 in flight
# measured ~5x faster and far less variable than a single whole-object GET on
# tens-of-MB S3 objects (2--8 MiB chunks yield too few concurrent streams).
# Callers that also parallelize across files should keep files x chunks near
# their store's connection-pool size.
_READ_CHUNK_SIZE_BYTES: int = 1024 * 1024
_READ_CHUNK_CONCURRENCY: int = 8
# All chunked reads on one event loop share this cap on in-flight ranges
_READ_INFLIGHT_LIMIT: int = 256
_read_inflight: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Semaphore
] = weakref.WeakKeyDictionary()


def _inflight_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    semaphore = _read_inflight.get(loop)
    if semaphore is None:
        semaphore = asyncio.Semaphore(_READ_INFLIGHT_LIMIT)
        _read_inflight[loop] = semaphore
    return semaphore


async def _get_range_hedged(
    store: AsyncReadableStore,
    key: str,
    start: int,
    end: int,
    hedge_after: float | None,
) -> bytes:
    if hedge_after is None:
        return bytes(await store.get_range_async(key, start=start, end=end))
    tasks = [asyncio.ensure_future(store.get_range_async(key, start=start, end=end))]
    try:
        done, _ = await asyncio.wait(tasks, timeout=hedge_after)
        if not done:
            tasks.append(
                asyncio.ensure_future(store.get_range_async(key, start=start, end=end))
            )
        pending = set(tasks)
        while True:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                if task.exception() is None:
                    return bytes(task.result())
            if not pending:
                return bytes(done.pop().result())
    finally:
        for task in tasks:
            task.cancel()


async def obstore_read_chunked(
    store: AsyncReadableStore,
    key: str,
    chunk_size: int = _READ_CHUNK_SIZE_BYTES,
    max_concurrent: int = _READ_CHUNK_CONCURRENCY,
    hedge_after: float | None = None,
) -> bytes:
    """Reads a whole object, fetching large objects as parallel byte ranges.

    A single whole-object GET runs at single-stream throughput; splitting
    large objects (e.g. tens-of-MB HDF5 granules) into ``chunk_size`` byte
    ranges fetched concurrently recovers multi-stream throughput. Objects of
    at most ``chunk_size`` bytes are read with a single range GET; larger
    objects are split with at most ``max_concurrent`` ranges in flight, then
    reassembled in order. All chunked reads running on one event loop share a
    limit of 256 ranges in flight, plus their duplicate requests when
    ``hedge_after`` is set; the default settings never reach it for a single
    object.

    Parameters
    ----------
    store : AsyncReadableStore
        obspec-conforming store to read from (e.g. an obstore store)
    key : str
        Object key (bucket-relative path)
    chunk_size : int, optional
        Byte-range size per GET, by default 1 MiB
    max_concurrent : int, optional
        Maximum concurrent range GETs for one object, by default 8
    hedge_after : float | None, optional
        Seconds after which a range still outstanding is requested a second
        time. The first successful reply wins; a failure is raised when the
        original request fails before the second is sent, or when both fail.
        By default None (no duplicate requests)

    Returns
    -------
    bytes
        The complete object payload

    Raises
    ------
    FileNotFoundError
        If the object does not exist. obstore's ``NotFoundError`` subclasses
        plain ``Exception``, so it is translated here (mirroring
        ``obstore_read_range``) to keep callers' retry semantics sane.
    """
    try:
        meta = await store.head_async(key)
        size = int(meta["size"])
        # An empty object has no byte range to request (obstore rejects
        # start == end).  NNJA publishes one for a cycle its sensor did not
        # observe: a legitimate empty file, not a failure.
        if size == 0:
            return b""
        inflight = _inflight_semaphore()

        if size <= chunk_size:
            async with inflight:
                return await _get_range_hedged(store, key, 0, size, hedge_after)

        semaphore = asyncio.Semaphore(max_concurrent)

        async def _fetch_range(start: int) -> bytes:
            async with semaphore, inflight:
                return await _get_range_hedged(
                    store, key, start, min(start + chunk_size, size), hedge_after
                )

        chunks = await asyncio.gather(
            *(_fetch_range(start) for start in range(0, size, chunk_size))
        )
    except (FileNotFoundError, obs.exceptions.NotFoundError):
        raise FileNotFoundError(f"Object {key} not found in store") from None
    return b"".join(chunks)


async def obstore_fetch_to_cache(
    store: AsyncReadableStore,
    key: str,
    cache_dir: str,
    byte_offset: int = 0,
    byte_length: int | None = None,
    cache_key: str | None = None,
    chunked: bool = False,
    atomic: bool = False,
    chunk_size: int = _READ_CHUNK_SIZE_BYTES,
    max_concurrent: int = _READ_CHUNK_CONCURRENCY,
    hedge_after: float | None = None,
) -> str:
    """Fetches a byte range of an object into a local cache file.

    Skips the fetch entirely when the cache file already exists. The cache
    file name defaults to ``sha256(key + str(byte_offset))``; callers
    migrating from fsspec-based fetching should pass an explicit ``cache_key``
    hashed from their historical (e.g. bucket-prefixed) path so existing warm
    caches remain valid.

    Parameters
    ----------
    store : AsyncReadableStore
        obspec-conforming store to read from (e.g. an obstore store)
    key : str
        Object key (bucket-relative path)
    cache_dir : str
        Directory to place the cache file in
    byte_offset : int, optional
        Start byte, by default 0
    byte_length : int | None, optional
        Number of bytes to read, by default None (read to end)
    cache_key : str | None, optional
        Explicit cache file name, by default None (sha256 of key + offset)
    chunked : bool, optional
        Fetch the object as concurrent byte-range chunks via
        :func:`obstore_read_chunked`. Only valid for whole-object fetches
        (``byte_offset == 0`` and ``byte_length is None``), by default False
    atomic : bool, optional
        Publish the cache file atomically (same-directory temp file +
        ``os.replace``) so an interrupted or concurrent fetch of the same
        object can never leave a partial file behind as a poisoned cache
        entry. Intended for callers whose cache entries are plausibly written
        by several processes at once, by default False
    chunk_size : int, optional
        Byte-range size per GET for chunked fetches, by default 1 MiB
    max_concurrent : int, optional
        Maximum concurrent range GETs for chunked fetches, by default 8
    hedge_after : float | None, optional
        Delay before a slow range of a chunked fetch is requested a second
        time, by default None (no duplicate requests)

    Returns
    -------
    str
        Path to the local cache file
    """
    if chunked and (byte_offset != 0 or byte_length is not None):
        raise ValueError("chunked fetches only support whole-object reads")
    if cache_key is None:
        cache_key = sha256((key + str(byte_offset)).encode()).hexdigest()
    cache_path = os.path.join(cache_dir, cache_key)
    if Path(cache_path).is_file():
        return cache_path
    if chunked:
        data = await obstore_read_chunked(
            store,
            key,
            chunk_size=chunk_size,
            max_concurrent=max_concurrent,
            hedge_after=hedge_after,
        )
    else:
        data = await obstore_read_range(
            store, key, byte_offset=byte_offset, byte_length=byte_length
        )
    if atomic:
        await asyncio.to_thread(atomic_write_bytes, cache_path, data)
    else:
        await asyncio.to_thread(Path(cache_path).write_bytes, data)
    return cache_path


# Defaults for merging byte ranges of one object into fewer ranged GETs. On
# object stores the download time is set by bandwidth and the total throughput
# grows with the number of streams in flight (measured on S3: 64 x 1 MiB ranges
# reach about three times the rate of 4 x 16 MiB). The defaults therefore merge
# only adjacent ranges, so no unrequested bytes are downloaded, and keep merged
# requests small: fewer requests at the same download time. Hosts that limit
# the request rate are better served with a gap and a larger span.
_RANGE_MERGE_GAP_BYTES: int = 0
_RANGE_MERGE_SPAN_BYTES: int = 2 * 1024 * 1024


def coalesce_byte_ranges(
    ranges: Iterable[tuple[int, int]],
    max_gap: int = _RANGE_MERGE_GAP_BYTES,
    max_span: int = _RANGE_MERGE_SPAN_BYTES,
    min_spans: int = 1,
) -> list[tuple[int, int]]:
    """Merges byte ranges of one object into fewer, larger spans.

    Ranges that overlap, touch or lie at most ``max_gap`` bytes apart are
    merged into one span, as long as the span stays within ``max_span`` bytes.
    Every input range lies inside exactly one returned span. A single range
    larger than ``max_span`` is returned as its own span.

    Parameters
    ----------
    ranges : Iterable[tuple[int, int]]
        Byte ranges as (offset, length) pairs, in any order
    max_gap : int, optional
        Largest number of unrequested bytes read between two ranges to merge
        them, by default 0, which merges only overlapping or touching
        ranges
    max_span : int, optional
        Largest size in bytes of a merged span, by default 2 MiB
    min_spans : int, optional
        Number of spans to keep when there are at least as many separate
        ranges: the largest merged spans are split again between two ranges
        until this number is reached. Keeps that many requests in flight where
        parallel streams set the download rate, by default 1

    Returns
    -------
    list[tuple[int, int]]
        Merged spans as (start, end) byte positions, end exclusive, sorted by
        start

    Raises
    ------
    ValueError
        If a range has a negative offset or a length below one
    """
    spans: list[tuple[int, int]] = []
    # Per span, the places it can be split again: (end of the part before, start
    # of the part after) between two ranges that do not overlap
    cuts: list[list[tuple[int, int]]] = []
    for offset, length in sorted(set(ranges)):
        if offset < 0 or length < 1:
            raise ValueError(f"Invalid byte range (offset={offset}, length={length})")
        end = offset + length
        if spans:
            start, last_end = spans[-1]
            # A range inside the current span always joins it, so that every
            # range stays within a single span
            if end <= last_end or (
                offset - last_end <= max_gap and end - start <= max_span
            ):
                if offset >= last_end:
                    cuts[-1].append((last_end, offset))
                spans[-1] = (start, max(end, last_end))
                continue
        spans.append((offset, end))
        cuts.append([])
    while len(spans) < min_spans:
        # Split the largest span that can be split, as close to its middle as
        # the ranges allow
        index = max(
            (i for i in range(len(spans)) if cuts[i]),
            key=lambda i: spans[i][1] - spans[i][0],
            default=None,
        )
        if index is None:
            break
        start, end = spans[index]
        left_end, right_start = min(
            cuts[index], key=lambda cut: abs(cut[0] + cut[1] - start - end)
        )
        spans[index : index + 1] = [(start, left_end), (right_start, end)]
        cuts[index : index + 1] = [
            [cut for cut in cuts[index] if cut[0] < left_end],
            [cut for cut in cuts[index] if cut[1] > right_start],
        ]
    return spans


# Strong references to the span downloads started by
# obstore_prefetch_ranges_to_cache, the event loop only keeps weak ones
_range_downloads: set[asyncio.Task[None]] = set()


def obstore_prefetch_ranges_to_cache(
    store: AsyncReadableStore,
    key: str,
    ranges: Sequence[tuple[int, int]],
    cache_dir: str,
    cache_keys: Sequence[str] | None = None,
    max_gap: int = _RANGE_MERGE_GAP_BYTES,
    max_span: int = _RANGE_MERGE_SPAN_BYTES,
    semaphore: asyncio.Semaphore | None = None,
    min_requests: int = 1,
    retries: int = 0,
    task_timeout: float | None = None,
    inflight: dict[str, asyncio.Future[str]] | None = None,
) -> list[asyncio.Future[str]]:
    """Starts fetching many byte ranges of one object into one cache file each.

    The batched counterpart of :func:`obstore_fetch_to_cache`: ranges that are
    already cached are skipped, the remaining ones are merged with
    :func:`coalesce_byte_ranges` and each merged span is read with a single
    ranged GET in the background. The span is then cut back into the requested
    ranges, each published atomically under its own cache file name, so the
    cache layout is the same as fetching every range on its own.

    Must be called on a running event loop. The downloads have started when
    the function returns; each returned future completes as soon as the span
    holding its range has arrived, so callers can process ranges while others
    are still downloading. Cancelling all futures of a span cancels its
    download.

    Parameters
    ----------
    store : AsyncReadableStore
        obspec-conforming store to read from (e.g. an obstore store)
    key : str
        Object key (bucket-relative path)
    ranges : Sequence[tuple[int, int]]
        Byte ranges to fetch as (offset, length) pairs
    cache_dir : str
        Directory to place the cache files in
    cache_keys : Sequence[str] | None, optional
        Cache file name of each range, by default None (sha256 of key +
        offset, as in :func:`obstore_fetch_to_cache`)
    max_gap : int, optional
        Largest gap in bytes between two ranges read in one request, by
        default 0 (only adjacent ranges are merged)
    max_span : int, optional
        Largest size in bytes of one request, by default 2 MiB
    min_requests : int, optional
        Number of requests to keep when there are at least as many separate
        ranges, see ``min_spans`` of :func:`coalesce_byte_ranges`, by default 1
    semaphore : asyncio.Semaphore | None, optional
        Bounds the requests in flight, shared between calls when several
        objects are fetched at once, by default None (unbounded)
    retries : int, optional
        Number of retries of each request on transient errors, by default 0
    task_timeout : float | None, optional
        Timeout in seconds of each request attempt, by default None
    inflight : dict[str, asyncio.Future[str]] | None, optional
        In-flight downloads by cache file name, as used by :func:`fetch_once`.
        A range already in flight there is not requested again, and the ranges
        started here are entered until they finish, so that a later
        ``fetch_once`` of the same cache file awaits this download. By default
        None

    Returns
    -------
    list[asyncio.Future[str]]
        One future per range, in the order of ``ranges``, resolving to the
        path of its cache file. It raises FileNotFoundError if the object does
        not exist and OSError if the store returns fewer bytes than requested.
    """
    if cache_keys is None:
        cache_keys = [
            sha256((key + str(offset)).encode()).hexdigest() for offset, _ in ranges
        ]
    if len(cache_keys) != len(ranges):
        raise ValueError("cache_keys and ranges must have the same length")
    loop = asyncio.get_running_loop()

    def _retrieve(future: asyncio.Future[str]) -> None:
        # Mark a failure as seen, the same error reaches every awaiting caller
        if not future.cancelled():
            future.exception()

    # One future per cache file; ranges still to download are in ``missing``
    futures: dict[str, asyncio.Future[str]] = {}
    missing: dict[str, tuple[int, int]] = {}
    for name, (offset, length) in zip(cache_keys, ranges):
        if name in futures:
            continue
        shared = inflight.get(name) if inflight is not None else None
        if shared is not None and shared.get_loop() is loop:
            futures[name] = shared
            continue
        future: asyncio.Future[str] = loop.create_future()
        future.add_done_callback(_retrieve)
        futures[name] = future
        path = os.path.join(cache_dir, name)
        if Path(path).is_file():
            future.set_result(path)
            continue
        missing[name] = (int(offset), int(length))
        if inflight is not None:
            inflight[name] = future

            def _forget(done: asyncio.Future[str], name: str = name) -> None:
                if inflight.get(name) is done:
                    del inflight[name]

            future.add_done_callback(_forget)

    def _publish(start: int, data: bytes, members: list[str]) -> None:
        view = memoryview(data)
        for name in members:
            offset, length = missing[name]
            atomic_write_bytes(
                os.path.join(cache_dir, name),
                view[offset - start : offset - start + length],
            )

    async def _read(start: int, end: int) -> bytes:
        try:
            data = bytes(await store.get_range_async(key, start=start, end=end))
        except (FileNotFoundError, obs.exceptions.NotFoundError):
            raise FileNotFoundError(f"Object {key} not found in store") from None
        if len(data) != end - start:
            raise OSError(
                f"Short read of {key}: expected {end - start} bytes at offset "
                f"{start}, received {len(data)}"
            )
        return data

    async def _fetch_span(start: int, end: int, members: list[str]) -> None:
        try:
            async with semaphore or contextlib.nullcontext():
                data = await async_retry(
                    _read,
                    start,
                    end,
                    retries=retries,
                    backoff=1.0,
                    task_timeout=task_timeout,
                    exceptions=(OSError, TimeoutError),
                    no_retry=(FileNotFoundError,),
                )
            await asyncio.to_thread(_publish, start, data, members)
        except asyncio.CancelledError:
            for name in members:
                futures[name].cancel()
            raise
        except Exception as error:
            for name in members:
                if not futures[name].done():
                    futures[name].set_exception(error)
            return
        for name in members:
            if not futures[name].done():
                futures[name].set_result(os.path.join(cache_dir, name))

    for start, end in coalesce_byte_ranges(
        missing.values(), max_gap=max_gap, max_span=max_span, min_spans=min_requests
    ):
        members = [
            name
            for name, (offset, length) in missing.items()
            if start <= offset and offset + length <= end and not futures[name].done()
        ]
        task = loop.create_task(_fetch_span(start, end, members))
        _range_downloads.add(task)
        task.add_done_callback(_range_downloads.discard)

        def _cancel_span(
            _: asyncio.Future[str],
            task: asyncio.Task[None] = task,
            members: list[str] = members,
        ) -> None:
            # Stop the download once nobody waits for any of its ranges
            if all(futures[name].cancelled() for name in members):
                task.cancel()

        for name in members:
            futures[name].add_done_callback(_cancel_span)

    return [futures[name] for name in cache_keys]


async def obstore_fetch_ranges_to_cache(
    store: AsyncReadableStore,
    key: str,
    ranges: Sequence[tuple[int, int]],
    cache_dir: str,
    cache_keys: Sequence[str] | None = None,
    max_gap: int = _RANGE_MERGE_GAP_BYTES,
    max_span: int = _RANGE_MERGE_SPAN_BYTES,
    semaphore: asyncio.Semaphore | None = None,
    min_requests: int = 1,
    retries: int = 0,
    task_timeout: float | None = None,
) -> list[str]:
    """Fetches many byte ranges of one object into one cache file per range.

    Awaits all downloads started by :func:`obstore_prefetch_ranges_to_cache`,
    see there for how ranges are merged into requests and cached.

    Parameters
    ----------
    store : AsyncReadableStore
        obspec-conforming store to read from (e.g. an obstore store)
    key : str
        Object key (bucket-relative path)
    ranges : Sequence[tuple[int, int]]
        Byte ranges to fetch as (offset, length) pairs
    cache_dir : str
        Directory to place the cache files in
    cache_keys : Sequence[str] | None, optional
        Cache file name of each range, by default None (sha256 of key +
        offset, as in :func:`obstore_fetch_to_cache`)
    max_gap : int, optional
        Largest gap in bytes between two ranges read in one request, by
        default 0 (only adjacent ranges are merged)
    max_span : int, optional
        Largest size in bytes of one request, by default 2 MiB
    min_requests : int, optional
        Number of requests to keep when there are at least as many separate
        ranges, see ``min_spans`` of :func:`coalesce_byte_ranges`, by default 1
    semaphore : asyncio.Semaphore | None, optional
        Bounds the requests in flight, by default None (unbounded)
    retries : int, optional
        Number of retries of each request on transient errors, by default 0
    task_timeout : float | None, optional
        Timeout in seconds of each request attempt, by default None

    Returns
    -------
    list[str]
        Paths of the cache files, in the order of ``ranges``

    Raises
    ------
    FileNotFoundError
        If the object does not exist
    OSError
        If the store returns fewer bytes than requested
    """
    return await gather_settled(
        *obstore_prefetch_ranges_to_cache(
            store,
            key,
            ranges,
            cache_dir,
            cache_keys=cache_keys,
            max_gap=max_gap,
            max_span=max_span,
            min_requests=min_requests,
            semaphore=semaphore,
            retries=retries,
            task_timeout=task_timeout,
        )
    )


async def fetch_once(
    inflight: dict[str, asyncio.Future[str]],
    key: str,
    download: Callable[[], Awaitable[str]],
) -> str:
    """Await one shared download for concurrent requests of the same file.

    Callers on the running event loop that request ``key`` while a download is in
    flight await that download instead of starting another. The entry is removed
    when the download finishes, so a failure reaches every waiting caller and the
    next request retries. A task from another event loop is not reused.

    Parameters
    ----------
    inflight : dict[str, asyncio.Future[str]]
        In-flight downloads by key, owned by the caller (one per data source)
    key : str
        Cache file name identifying the download
    download : Callable[[], Awaitable[str]]
        Starts the download and returns the cache file path

    Returns
    -------
    str
        Path to the local cache file
    """
    task = inflight.get(key)
    if task is None or task.get_loop() is not asyncio.get_running_loop():
        task = asyncio.ensure_future(download())
        inflight[key] = task

        def _forget(done: asyncio.Future[str]) -> None:
            if inflight.get(key) is done:
                del inflight[key]

        task.add_done_callback(_forget)
    # Shield so one cancelled caller does not abort the download for the others
    return await asyncio.shield(task)


class LocalCachingStore(zarr.storage.WrapperStore):
    """Wraps a read-only zarr store with a local on-disk cache backed by a zarr
    LocalStore, intended for append-only immutable archive stores.

    Chunk data is cached indefinitely: existing chunks never change and newly
    appended data arrives under new keys (a cache miss). Metadata objects
    (``zarr.json`` / ``.zarray`` / ``.zgroup`` / ``.zattrs`` / ``.zmetadata``)
    encode the growing shape and attrs, so they are always refetched to keep a
    warm/persisted cache from going blind to newly appended data. Ranged reads
    (e.g. sharded stores) bypass the cache entirely — caching is a no-op for
    sharded stores.

    Concurrent reads of the same uncached key are de-duplicated with a per-key
    lock (double-checked against the cache), so a chunk is fetched and written
    at most once even under Zarr's concurrent chunk fan-out. Locks are shared
    process-wide and keyed by (cache directory, key), so separate store
    instances caching to the same directory de-duplicate against each other.

    Parameters
    ----------
    store : zarr.abc.store.Store
        Remote store to cache reads from
    cache_storage : str
        Local directory to store cached objects in. Must be unique per remote
        store, cached objects are keyed by their in-store path only.
    """

    # Metadata keys mutate as archives append (shape/attrs), so are never
    # cached. Covers both Zarr v3 (zarr.json) and v2 (.z*, incl. consolidated
    # .zmetadata) — ARCO/WB2 are v2 despite the "-v3" store name.
    _METADATA_SUFFIXES = ("zarr.json", ".zmetadata", ".zarray", ".zgroup", ".zattrs")

    # Class-level so every instance caching to the same directory shares the
    # same per-key locks. Held only across a cache miss, so distinct chunks
    # still fetch concurrently. Keyed by "{cache directory}::{key}".
    _fetch_locks: ClassVar[dict[str, asyncio.Lock]] = {}

    def __init__(self, store: zarr.abc.store.Store, cache_storage: str) -> None:
        super().__init__(store)
        self._cache_path = cache_storage
        self._cache = zarr.storage.LocalStore(cache_storage)

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        # Ranged reads (e.g. sharded stores) are not cached.
        if byte_range is not None:
            return await self._store.get(key, prototype, byte_range)

        # Metadata mutates as the archive appends; always refetch it so a warm
        # cache does not miss newly available data.
        if key.endswith(self._METADATA_SUFFIXES):
            return await self._store.get(key, prototype)

        # Fast path: cache hit needs no lock.
        cached = await self._cache.get(key, prototype)
        if cached is not None:
            return cached

        # Slow path: serialise concurrent fetchers of this same key. setdefault
        # is atomic here: asyncio runs single-threaded and there is no await
        # between lookup and insert.
        lock_key = f"{self._cache_path}::{key}"
        lock = self._fetch_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            try:
                # Re-check under the lock: a prior holder may have filled the cache.
                cached = await self._cache.get(key, prototype)
                if cached is not None:
                    return cached
                value = await self._store.get(key, prototype)
                if value is not None:
                    # The cache is best-effort: a write failure (disk full,
                    # permissions, ...) must not fail a read that already
                    # succeeded against the remote store.
                    try:
                        await self._cache.set(key, value)
                    except Exception as e:
                        logger.warning(f"Failed to write {key} to local cache: {e}")
                return value
            finally:
                # Drop the entry while the lock is still held so the dict does
                # not grow with every key ever missed — and so no task can ever
                # remove a lock that belongs to someone else. Waiters already
                # holding a reference acquire the stale lock, re-check the
                # cache, and hit it.
                self._fetch_locks.pop(lock_key, None)


def obstore_zarr_store(
    url: str,
    cache_storage: str | None = None,
    credential_provider: Any | None = None,
    auth_token: str | None = None,
    store_kwargs: dict[str, Any] | None = None,
) -> zarr.abc.store.Store:
    """Creates a read-only zarr store backed by obstore from a store URL.

    Serves as the single integration point for obstore-backed zarr reads, use
    this over hand-rolled fsspec stores for cloud Zarr data sources.

    Parameters
    ----------
    url : str
        Store URL, e.g. "gs://bucket/path/to/store.zarr". Scheme dispatch
        (s3://, gs://, az://, file://, ...) is handled by
        :func:`obstore.store.from_url`.
    cache_storage : str | None, optional
        Local cache directory. If provided, whole-object reads are cached to
        a URL-specific sub-directory via :class:`LocalCachingStore`, by
        default None (no caching)
    credential_provider : Any | None, optional
        An obstore credential provider for authenticated access. Takes
        precedence over ``auth_token``, by default None
    auth_token : str | None, optional
        Bearer token sent as an ``Authorization`` header for authenticated
        access, by default None
    store_kwargs : dict[str, Any] | None, optional
        Additional configuration forwarded to :func:`obstore.store.from_url`,
        e.g. ``{"skip_signature": True}`` for anonymous access to public
        buckets, by default None

    Returns
    -------
    zarr.abc.store.Store
        Read-only zarr store
    """
    import obstore.store

    if store_kwargs is None:
        store_kwargs = {}

    # Store construction mirrors titiler-cmr: prefer a credential provider,
    # fall back to a bearer token, else anonymous / config-driven access.
    if credential_provider is not None:
        store = obstore.store.from_url(
            url, credential_provider=credential_provider, **store_kwargs
        )
    elif auth_token:
        client_options = {"default_headers": {"Authorization": f"Bearer {auth_token}"}}
        store = obstore.store.from_url(
            url, client_options=client_options, **store_kwargs
        )
    else:
        store = obstore.store.from_url(url, **store_kwargs)

    zstore: zarr.abc.store.Store = zarr.storage.ObjectStore(store, read_only=True)
    if cache_storage is not None:
        # URL-derived sub-directory to avoid key collisions between stores
        # sharing a cache root
        cache_storage = os.path.join(
            cache_storage, sha256(url.encode()).hexdigest()[:16]
        )
        zstore = LocalCachingStore(zstore, cache_storage)
    return zstore


T = TypeVar("T")


# Physical constants for radiance-to-brightness-temperature conversion
# -----------------------------------------------------------------------------
# First radiation constant C1 = 2hc² in mW/(m²·sr·cm⁻⁴)
# https://physics.nist.gov/cuu/Constants/Table/allascii.txt
PLANCK_C1: float = 1.191042972e-5  # mW/(m²·sr·cm⁻⁴)   W m^2 sr^-1

# Second radiation constant C2 = hc/k in K·cm
# https://physics.nist.gov/cuu/Constants/Table/allascii.txt
PLANCK_C2: float = 1.438776877  # K·cm


def radiance_to_bt(
    radiance: np.ndarray,
    wavenumber: np.ndarray | float,
    band_correction: tuple[float, float] | None = None,
    correction_formula: Literal["additive", "divisive"] = "additive",
) -> np.ndarray:
    """Convert spectral radiance to brightness temperature via inverse Planck function.

    Computes brightness temperature from calibrated spectral radiance using:

        T* = C2 * ν / ln(1 + C1 * ν³ / L)

    where C1 and C2 are the first and second radiation constants, ν is the
    wavenumber, and L is the spectral radiance.

    Optionally applies band correction for microwave/infrared sensors:

    - **Additive** (default): T = A + B * T* (AVHRR, MHS style)
    - **Divisive**: T = (T* - A) / B (AMSU-A style)

    Parameters
    ----------
    radiance : np.ndarray
        Spectral radiance in mW/(m²·sr·cm⁻¹). Can be 1D (n_obs,), 2D (n_obs, n_channels),
        or any shape. NaN and non-positive values are preserved as NaN in output.
    wavenumber : np.ndarray | float
        Central wavenumber(s) in cm⁻¹. If array, must broadcast with radiance
        (e.g., shape (n_channels,) for radiance shape (n_obs, n_channels)).
    band_correction : tuple[float, float] | None, optional
        Band correction coefficients (A, B). If None, pure Planck inversion is used.
        For per-channel corrections, call this function per-channel.
    correction_formula : {"additive", "divisive"}, optional
        How to apply band correction:
        - "additive": T = A + B * T* (default, used by AVHRR, MHS)
        - "divisive": T = (T* - A) / B (used by AMSU-A)

    Returns
    -------
    np.ndarray
        Brightness temperature in Kelvin, same shape as radiance.
        Invalid radiance values (≤0 or NaN) yield NaN.

    Notes
    -----
    Uses NIST CODATA 2018 radiation constants:
    - C1 = 1.191042972e-5 mW/(m²·sr·cm⁻⁴)
    - C2 = 1.438776877 K·cm

    Examples
    --------
    Pure Planck inversion for hyperspectral sounder (IASI, CrIS):

    >>> wavenumbers = np.array([650.0, 700.0, 750.0])  # cm⁻¹
    >>> radiance = np.array([[10.0, 12.0, 15.0]])  # mW/(m²·sr·cm⁻¹)
    >>> bt = radiance_to_bt(radiance, wavenumbers)

    With band correction for microwave sounder (MHS):

    >>> radiance = np.array([5.0, 6.0, 7.0])  # single channel
    >>> bt = radiance_to_bt(radiance, 18.75, band_correction=(0.5, 0.998))
    """
    nu = np.asarray(wavenumber)
    nu3 = nu * nu * nu

    # Compute inverse Planck, suppressing warnings for invalid radiance.
    # log(1 + x) rather than log1p: the argument is e^(C2·nu/T) - 1, which
    # never falls below ~16 over Earth scenes, so log1p buys no accuracy
    # here and is measurably slower.
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = PLANCK_C2 * nu / np.log(1.0 + PLANCK_C1 * nu3 / radiance)

    # Mask invalid radiance (≤0 or NaN) → NaN in output
    invalid = ~(radiance > 0)
    if np.any(invalid):
        t_star = np.where(invalid, np.nan, t_star)

    # Apply band correction if provided
    if band_correction is not None:
        a, b = band_correction
        if correction_formula == "additive":
            bt = a + b * t_star
        else:  # divisive
            bt = (t_star - a) / b
    else:
        bt = t_star

    return bt


_DICT_STRING_TYPE = pa.dictionary(pa.int8(), pa.utf8())


def table_to_dataframe(
    table: pa.Table,
    dict_string_columns: Collection[str] = (),
) -> pd.DataFrame:
    """Convert an Arrow table to a DataFrame with Arrow-backed dtypes.

    Every column is converted with ``types_mapper=pd.ArrowDtype``, so the
    returned frame holds the table's buffers directly — chunked columns
    included, without consolidation — and ``pa.Table.from_pandas`` on the
    result is zero-copy, letting consumers project, filter, and thin in
    Arrow despite being handed a DataFrame.

    Parameters
    ----------
    table : pa.Table
        Table to convert. May be chunked; chunks are preserved.
    dict_string_columns : Collection[str], optional
        Names of low-cardinality string columns to dictionary-encode
        (``dictionary<int8, string>``, at most 128 distinct values) before
        conversion, cutting per-row string overhead on large frames. Only
        pass columns with few distinct values — encoding a high-cardinality
        column costs memory instead of saving it. Names absent from the
        table, or present but not string-typed, are ignored.

    Returns
    -------
    pd.DataFrame
        Frame whose every column is a ``pd.ArrowDtype``.
    """
    schema = table.schema
    for col in dict_string_columns:
        if col in schema.names and pa.types.is_string(schema.field(col).type):
            idx = schema.get_field_index(col)
            schema = schema.set(idx, schema.field(col).with_type(_DICT_STRING_TYPE))
    if schema is not table.schema:
        table = table.cast(schema)
    return table.to_pandas(types_mapper=pd.ArrowDtype)


# Native temporal statistics for data sources

_DESCRIPTIONS = {
    "mean": "averaged",
    "sum": "accumulated (summed)",
    "min": "reduced to the minimum",
    "max": "reduced to the maximum",
}


@dataclass
class StatisticPlan:
    """One statistic variable and its sample coordinates, shaped ``(target, sample)``."""

    slot: int
    base: str
    modifier: str
    samples: np.ndarray


def plan_statistics(
    variable: Sequence[str],
    target_times: np.ndarray,
    delta_t: np.timedelta64,
    supported: Sequence[str],
    validate: Callable[[list[Any]], None] | None = None,
    source: str = "Data source",
    verbose: bool = False,
) -> tuple[list[tuple[int, str]], list[StatisticPlan], dict[str, Any]]:
    """Plan a request as ``plain, stats, attrs = plan_statistics(...)``.

    Parameters
    ----------
    variable : Sequence[str]
        Plain or statistic-qualified labels, in output variable order
    target_times : np.ndarray
        Output targets: ``datetime64`` valid times or ``timedelta64`` lead times
        (of one initialization time)
    delta_t : np.timedelta64
        Sampling interval of the source
    supported : Sequence[str]
        Statistic methods the source declares in its lexicon
    validate : Callable[[list[Any]], None] | None, optional
        Source validation of every planned sample, called once with the sorted unique
        ``datetime`` (or ``timedelta`` for lead time targets) values before anything
        is fetched; should raise ValueError for samples the source cannot provide
    source : str, optional
        Source name used for operation logging
    verbose : bool, optional
        Log the reduction and window of each statistic

    Returns
    -------
    plain : list[tuple[int, str]]
        Output slot and name of each plain variable
    stats : list[StatisticPlan]
        Statistic variables and their sample coordinates
    attrs : dict[str, Any]
        Statistics metadata to attach to the output

    Raises
    ------
    ValueError
        If a label is empty, duplicated or uses a method the source does not support
    """
    plain: list[tuple[int, str]] = []
    stats: list[StatisticPlan] = []
    metadata: dict[str, Any] = {}
    seen: set[tuple[str, str]] = set()
    is_time = np.issubdtype(target_times.dtype, np.datetime64)
    sample_times = source_times if is_time else source_lead_times
    for slot, label in enumerate(map(str, variable)):
        base, separator, qualifier = label.partition(":")
        if not base:
            raise ValueError("Variable name must not be empty")
        info = (
            time_statistic_metadata(qualifier)
            if separator and "::" not in label
            else {}
        )
        if info and str(info["method"]) not in supported:
            raise ValueError(
                f"Time statistic '{info['method']}' in '{label}' is not supported by "
                f"this source, supported: {tuple(supported)}"
            )
        quantity = (base, str(info.get("modifier", ""))) if info else (label, "")
        if quantity in seen:
            raise ValueError("Requested variables contain duplicate quantities")
        seen.add(quantity)
        if not info:
            plain.append((slot, label))
            continue
        modifier = str(info["modifier"])
        stats.append(
            StatisticPlan(
                slot, base, modifier, sample_times(modifier, target_times, delta_t)
            )
        )
        metadata[label] = info
        if verbose:
            logger.info(
                f"{source}: {label} {_DESCRIPTIONS.get(str(info['method']), 'reduced')} "
                f"over {modifier} (left-open/right-closed window)"
            )
    if validate is not None and stats:
        convert = as_datetime if is_time else as_timedelta
        validate(sorted({convert(t) for plan in stats for t in plan.samples.ravel()}))
    return plain, stats, {E2S_STATISTICS: metadata} if metadata else {}


async def reduce_statistics(
    out: np.ndarray,
    stats: Sequence[StatisticPlan],
    fetch: Callable[[Any, str], Awaitable[np.ndarray]],
    async_workers: int | None = None,
    desc: str = "Fetching time statistic samples",
    verbose: bool = True,
) -> None:
    """Fetch the planned samples and reduce them into the output array.

    Statistic variables are processed one target at a time. The samples of a window
    are fetched by a bounded worker pool into a single transient stack, reduced with
    the registered statistic and written to ``out``. Peak memory is therefore one
    window of fields (window length times grid size), independent of the request
    size. Fetch failures propagate; there are no partial windows.

    Parameters
    ----------
    out : np.ndarray
        Output array ``(target, variable, ...)``, written in place
    stats : Sequence[StatisticPlan]
        Statistic entries from :py:func:`plan_statistics`
    fetch : Callable[[Any, str], Awaitable[np.ndarray]]
        Source function ``fetch(coordinate, base_variable)`` returning one field
        with the grid shape of ``out`` (lexicon modifiers applied)
    async_workers : int | None, optional
        Maximum concurrent sample fetches within a window, by default 4
    desc : str, optional
        Progress bar description
    verbose : bool, optional
        Show the progress bar, by default True
    """
    jobs = [
        (plan.slot, i, plan.base, plan.modifier, coords)
        for plan in stats
        for i, coords in enumerate(plan.samples)
    ]
    for job in tqdm(jobs, desc=desc, disable=not verbose):
        await _reduce_window(out, job, fetch, async_workers or 4)


async def _reduce_window(
    out: np.ndarray,
    job: tuple[int, int, str, str, np.ndarray],
    fetch: Callable[[Any, str], Awaitable[np.ndarray]],
    workers: int,
) -> None:
    """Fetch one window of samples into a stack and reduce it into ``out``"""
    slot, i, base, modifier, coords = job
    stack = np.empty((len(coords),) + out.shape[2:], dtype=out.dtype)

    async def sample(k: int) -> None:
        stack[k] = await fetch(coords[k], base)

    await map_with_concurrency(
        range(len(coords)), sample, async_workers=workers, verbose=False
    )
    out[i, slot] = reduce_samples(modifier, stack)


def as_datetime(coord: Any) -> datetime:
    """Convert a ``datetime64`` sample coordinate to a naive UTC ``datetime``."""
    return pd.Timestamp(coord).to_pydatetime()


def as_timedelta(coord: Any) -> timedelta:
    """Convert a ``timedelta64`` sample coordinate to a ``timedelta``."""
    return pd.Timedelta(coord).to_pytimedelta()


async def map_with_concurrency(
    items: Sequence[T],
    function: Callable[[T], Awaitable[None]],
    desc: str = "Fetching time statistic samples",
    verbose: bool = True,
    async_workers: int | None = None,
    task_timeout: float | None = None,
) -> None:
    """Apply an async function to source-owned items with bounded concurrency.

    A fixed worker pool bounds both live fetch tasks and decoded samples, rather
    than allocating one asyncio task per expanded timestamp. Fields are consumed
    immediately by the function; its return value is not retained. On failure or cancellation,
    all workers are canceled and awaited before returning to the caller.

    Parameters
    ----------
    items : Sequence[T]
        Source-owned work items, each consumed exactly once
    function : Callable[[T], Awaitable[None]]
        Coroutine processing an item, including any output assignment
    desc : str, optional
        Progress bar description
    verbose : bool, optional
        Show the progress bar, by default True
    async_workers : int | None, optional
        Maximum concurrent fetches, autoscaled when None
    task_timeout : float | None, optional
        Timeout in seconds of each fetch
    """

    workers = resolve_async_workers(async_workers, len(items))
    if workers < 1:
        raise ValueError("async_workers must be at least 1")
    pending = iter(items)
    with tqdm(total=len(items), desc=desc, disable=not verbose) as progress:

        async def worker() -> None:
            """Consume items until the shared iterator is exhausted"""
            for item in pending:
                if task_timeout is None:
                    await function(item)
                else:
                    await asyncio.wait_for(function(item), timeout=task_timeout)
                progress.update(1)

        tasks = [asyncio.create_task(worker()) for _ in range(min(workers, len(items)))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
