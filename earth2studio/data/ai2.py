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

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime
from threading import Lock
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from earth2studio.data.ace2 import ACE2ERA5Data
from earth2studio.data.utils import prep_data_inputs
from earth2studio.grids import resolve_grid, with_grid_metadata
from earth2studio.lexicon.ace import ACE2p5ERA5Lexicon, ACE2p5ERA5Lexicon6H
from earth2studio.utils.coords import E2S_STATISTICS
from earth2studio.utils.time_statistics import time_statistic_metadata
from earth2studio.utils.type import TimeArray, VariableArray

ACE2P5_BUCKET = "hf://buckets/allenai/ACE2.5-ERA5-reference-data"

_STORE_PATHS: dict[str, str] = {
    "1deg-daily": "1deg-8layer-daily/era5-1deg-8layer-daily-1940-2025.zarr",
    "1deg-6hourly": "1deg-8layer-6hourly/era5-1deg-8layer-6hourly-1940-2025.zarr",
    "4deg-daily": "4deg-8layer-daily/era5-4deg-8layer-daily-1940-2025.zarr",
}
_STORE_GRIDS: dict[str, str] = {
    "1deg-daily": "gaussian-f90",
    "1deg-6hourly": "gaussian-f90",
    "4deg-daily": "gaussian-4deg",
}


class ACE2p5ERA5:
    """ACE2.5-ERA5 reference data, read from the ERA5 Zarr stores in the bucket
    ``allenai/ACE2.5-ERA5-reference-data``.

    Each store matches one released ACE2.5-ERA5 checkpoint and serves the
    prognostic, forcing and diagnostic variables of that checkpoint. This is
    Ai2's processed ERA5, not the original ECMWF product: it uses Gaussian
    horizontal grids and eight vertically aggregated model layers. Values are
    read on demand. Native precipitation flux (``PRATEsfc``) is ``tpf``;
    accumulated precipitation depth (``tp``) is not provided. Surface height
    ``orog`` is in metres as stored, while ``z`` is converted to geopotential.
    Native means such as ``t2m:mean:24h`` (daily stores) and ``tauu:mean:6h``
    (6-hourly store) cover the time window ending at the requested timestamp.
    Variable coverage differs by store: the 6-hourly store does not publish the
    near-surface ``*_mean`` fields, and the 1-degree daily store has no stress.

    Parameters
    ----------
    store : str, optional
        Reference store to read. ``"1deg-daily"`` matches ``ace2.5-era5.tar``,
        ``"1deg-6hourly"`` matches ``ace2.5-era5-6h.tar`` and ``"4deg-daily"``
        matches ``ace2.5-era5-4deg.tar``. By default ``"1deg-daily"``.
    co2_fn : Callable[[Sequence[datetime]], np.ndarray] | None, optional
        Optional function returning global-mean CO2 concentration (ppm) for a list
        of UTC datetimes, as a numpy array of the same length. If provided, it
        replaces the CO2 series in the store. By default None.

    Warning
    -------
    The daily stores start on 1940-01-03; the 6-hourly store starts at 12Z on
    1940-01-01. All stores end on 2025-12-31. Requests outside a store's time
    range or for variables it does not contain raise an error.

    References
    ----------
    - ACE2.5-ERA5 model: https://huggingface.co/allenai/ACE2.5-ERA5
    - ACE2.5-ERA5 reference data: https://huggingface.co/buckets/allenai/ACE2.5-ERA5-reference-data

    Badges
    ------
    region:global dataclass:reanalysis dataset:era5 product:wind product:precip product:temp product:atmos
    """

    def __init__(
        self,
        store: Literal["1deg-daily", "1deg-6hourly", "4deg-daily"] = "1deg-daily",
        co2_fn: Callable[[Sequence[datetime]], np.ndarray] | None = None,
    ) -> None:
        if store not in _STORE_PATHS:
            raise ValueError(
                f"store must be one of {sorted(_STORE_PATHS)}, got {store!r}"
            )
        self._store = store
        self._grid = _STORE_GRIDS[store]
        self._co2_fn = co2_fn
        self.lexicon = (
            ACE2p5ERA5Lexicon6H if store == "1deg-6hourly" else ACE2p5ERA5Lexicon
        )
        self._dataset: xr.Dataset | None = None
        self._times: pd.DatetimeIndex | None = None
        self._open_lock = Lock()
        grid_coords = resolve_grid(self._grid).coords()
        self.lat = grid_coords["lat"].values
        self.lon = grid_coords["lon"].values

    @property
    def store(self) -> str:
        """Name of the reference store this source reads."""
        return self._store

    def _open(self) -> tuple[xr.Dataset, pd.DatetimeIndex]:
        """Open the store lazily, once per instance, and return it with its times."""
        with self._open_lock:
            if self._dataset is None or self._times is None:
                path = f"{ACE2P5_BUCKET}/{_STORE_PATHS[self._store]}"
                dataset = xr.open_zarr(path, chunks=None)
                try:
                    for name, expected in (
                        ("latitude", self.lat),
                        ("longitude", self.lon),
                    ):
                        axis = dataset.coords[name]
                        if (
                            axis.dims != (name,)
                            or axis.shape != expected.shape
                            or not np.allclose(axis.values, expected, atol=1e-4, rtol=0)
                        ):
                            raise ValueError(
                                f"{self._store} store {name} does not match "
                                f"the registered {self._grid} grid"
                            )
                    self._times = pd.DatetimeIndex(dataset["time"].values)
                except Exception:
                    dataset.close()
                    raise
                self._dataset = dataset
            return self._dataset, self._times

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Function to get data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC). Must exist in the store.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the ACE2.5 lexicon for the selected store.

        Returns
        -------
        xr.DataArray
            Data array with dimensions ``[time, variable, lat, lon]`` on the
            store's grid.
        """
        time_list, var_list_e2s = prep_data_inputs(time, variable)

        if "tp" in var_list_e2s:
            raise KeyError("ACE2.5-ERA5 provides precipitation flux 'tpf', not 'tp'")
        statistics = {}
        var_list_fme = []
        try:
            for label in var_list_e2s:
                name, separator, modifier = label.partition(":")
                if separator:
                    stat = time_statistic_metadata(modifier)
                    statistics[label] = stat
                    name = f"{name}:{stat['modifier']}"
                var_list_fme.append(self.lexicon[name][0])
        except KeyError as e:
            raise KeyError(f"Unknown ACE2.5-ERA5 variable id: {e}") from e

        dataset, store_times = self._open()
        requested = pd.DatetimeIndex(time_list)
        missing_times = requested.difference(store_times)
        if len(missing_times) > 0:
            raise ValueError(
                f"Times not available in the {self._store} store: "
                f"{list(missing_times[:5])}"
            )
        absent = [name for name in var_list_fme if name not in dataset.data_vars]
        if absent:
            raise KeyError(f"Variables {absent} are not in the {self._store} store")

        subset = dataset.sel(time=requested)[var_list_fme]
        n_times = len(requested)
        shape = (n_times, len(self.lat), len(self.lon))
        arrays = []
        for label, fme_name in zip(var_list_e2s, var_list_fme, strict=True):
            da = subset[fme_name]
            if "latitude" in da.dims:
                if "time" not in da.dims:
                    # Static field, repeated for every requested time
                    da = da.expand_dims(time=requested.values)
                values = np.array(
                    da.transpose("time", "latitude", "longitude").values, copy=True
                )
            else:
                # Time-only series, expanded across the grid
                series = np.asarray(da.values)
                if fme_name == "global_mean_co2" and self._co2_fn is not None:
                    series = np.asarray(self._co2_fn(time_list), dtype=series.dtype)
                values = np.broadcast_to(series[:, None, None], shape).copy()
            if label == "z":
                values *= 9.80665  # Reverse Ai2's geopotential-to-height conversion.
            arrays.append(
                xr.DataArray(
                    values,
                    dims=("time", "lat", "lon"),
                    coords={
                        "time": requested.values,
                        "lat": self.lat,
                        "lon": self.lon,
                    },
                )
            )

        stacked = xr.concat(arrays, dim="variable")
        stacked = stacked.assign_coords(variable=np.array(var_list_e2s, dtype=object))
        stacked = stacked.transpose("time", "variable", "lat", "lon")
        if statistics:
            stacked.attrs[E2S_STATISTICS] = statistics
        return with_grid_metadata(stacked, self._grid)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Async wrapper function to get data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the ACE2.5 lexicon for the selected store.

        Returns
        -------
        xr.DataArray
            Data array from ACE2.5-ERA5 reference data
        """
        return await asyncio.to_thread(self, time, variable)


class ACE2SXSHiELDData(ACE2ERA5Data):
    """ACE2S-X-SHiELD initial conditions and forcing from ``allenai/HiRO-ACEv2``.

    The files use the same layout as :class:`ACE2ERA5Data`: yearly
    ``initial_conditions/ic_{year}.nc`` and ``forcing_data/forcing_{year}.nc``.
    Initial conditions are published for 2014 and 2023. Forcing covers 2014
    through 2023.

    Parameters
    ----------
    mode : str
        Either ``"forcing"`` or ``"initial_conditions"``, by default
        ``"initial_conditions"``.
    co2_fn : Callable[[Sequence[datetime]], np.ndarray] | None, optional
        Optional replacement for the published global-mean CO2 series.
    cache : bool, optional
        Cache downloaded files locally, by default True.
    verbose : bool, optional
        Print download progress, by default True.

    References
    ----------
    - HiRO-ACEv2: https://arxiv.org/abs/2610.17693
    - Hugging Face: https://huggingface.co/allenai/HiRO-ACEv2

    Badges
    ------
    region:global dataclass:simulation product:atmos
    """

    _IC_ALLOWED_YEARS = [2014, 2023]
    _HF_REPO_ID = "allenai/HiRO-ACEv2"
    _LABEL = "ACE2S-X-SHiELD"
    _CACHE_NAME = "ace2s_xshield_data"

    def _with_datetime_time(self, ds: xr.Dataset) -> xr.Dataset:
        """Match the published Julian labels by their calendar fields."""
        index = ds.indexes["time"]
        if isinstance(index, xr.CFTimeIndex):
            ds = ds.assign_coords(time=index.to_datetimeindex(unsafe=True))
        return ds
