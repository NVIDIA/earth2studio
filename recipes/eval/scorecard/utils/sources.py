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

"""Source adapters the scorecard campaigns reference from yaml.

StormCast runs on a window of the HRRR grid: the model cuts it from the
registered ``hrrr`` grid at construction (``hrrr_lat_lim`` / ``hrrr_lon_lim``),
so the window has no registered name a campaign could pass to a regridder.
The helpers here rebuild that window from the same limits and wrap a source so the
forecast runner receives fields on the model grid::

    forcing_sources:
      - _target_: scorecard.utils.sources.stormcast_conditioning
        source: {_target_: earth2studio.data.ARCO_ERA5, cache: false}

:class:`ARCO_ERA5T` reads the recent months of the ARCO store that only the
preliminary ERA5T product covers yet. The IFS-initialized campaigns take sea
ice or sea-surface temperature from it.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, cast

from earth2studio.data import ARCO_ERA5, RegriddedSource
from earth2studio.data.utils import datasource_cache_dir
from earth2studio.grids import ProjectedGrid, resolve_grid, resolve_regridder


class ARCO_ERA5T(ARCO_ERA5):
    """ARCO ERA5 including the preliminary ERA5T months at its end.

    The ARCO store appends ERA5T, the preliminary product published about five
    days behind real time, after the final ERA5 period, and its attributes
    record where each ends: ``valid_time_stop`` (final ERA5) and
    ``valid_time_stop_era5t``. :class:`earth2studio.data.ARCO_ERA5` refuses
    times after the final ERA5 stop; this source accepts them up to 00 UTC of
    the ERA5T stop date. It learns that date when it opens the store, which
    every fetch does first, so the class method ``available`` still applies
    the final ERA5 stop until an instance has fetched.

    ERA5T values may still change slightly when the final ERA5 replaces them
    under the same chunk keys. The on-disk cache never refreshes a chunk, so
    this source caches in a directory of its own: a shared one would hand
    stale ERA5T chunks to :class:`earth2studio.data.ARCO_ERA5`. With
    ``cache=False``, every fetch reads the archive as it stands.

    Parameters
    ----------
    cache : bool, optional
        Cache data source in local memory, by default True
    verbose : bool, optional
        Print download progress, by default True
    async_timeout : int, optional
        Time in seconds after which the source cancels a download, by default
        600
    """

    _era5t_tmp_hash: str = ""

    async def _async_init(self) -> None:
        """Open the store, then extend the valid range to the ERA5T stop."""
        await super()._async_init()
        group = self.zarr_group
        stop = group.attrs.get("valid_time_stop_era5t") if group is not None else None
        if stop:
            # The attribute is a date. Stop at its 00 UTC, as ARCO_ERA5 does
            # with valid_time_stop: the store preallocates its time axis, so a
            # later hour of a partly ingested day returns fill values without
            # any error.
            type(self).ARCO_TIME_STOP = datetime.strptime(str(stop), "%Y-%m-%d")

    @property
    def cache(self) -> str:
        """Get the cache location, apart from the ARCO_ERA5 one."""
        if not self._era5t_tmp_hash:
            # One temporary folder per instance: fetches create it and calls
            # remove it again, so the suffix must stay the same.
            self._era5t_tmp_hash = uuid.uuid4().hex[:8]
        return datasource_cache_dir("arco_era5t", self._cache, self._era5t_tmp_hash)


#: StormCast v1 window of the HRRR grid, as ``earth2studio.models.px.StormCast``
#: cuts it by default (512 x 640 points over the central United States).
STORMCAST_LAT_LIM: tuple[int, int] = (273, 785)
STORMCAST_LON_LIM: tuple[int, int] = (579, 1219)


def stormcast_grid(
    hrrr_lat_lim: Sequence[int] = STORMCAST_LAT_LIM,
    hrrr_lon_lim: Sequence[int] = STORMCAST_LON_LIM,
) -> ProjectedGrid:
    """Build the StormCast model grid: a window of the registered ``hrrr`` grid.

    Parameters
    ----------
    hrrr_lat_lim : Sequence[int], optional
        Index limits along the HRRR ``y`` axis, by default the v1 window.
    hrrr_lon_lim : Sequence[int], optional
        Index limits along the HRRR ``x`` axis, by default the v1 window.

    Returns
    -------
    ProjectedGrid
        The model grid, identical to ``StormCast.grid`` for the same limits.
    """
    parent = cast(ProjectedGrid, resolve_grid("hrrr"))
    return ProjectedGrid(
        parent.y[slice(*hrrr_lat_lim)], parent.x[slice(*hrrr_lon_lim)], parent.crs
    )


def stormcast_conditioning(
    source: Any,
    source_grid: str = "latlon-0.25deg",
    method: str = "bilinear",
    hrrr_lat_lim: Sequence[int] = STORMCAST_LAT_LIM,
    hrrr_lon_lim: Sequence[int] = STORMCAST_LON_LIM,
    **options: Any,
) -> RegriddedSource:
    """Regrid a global source onto the StormCast grid for its conditioning slot.

    Parameters
    ----------
    source : DataSource | ForecastSource
        Global source on ``source_grid`` (for example ``ARCO_ERA5``).
    source_grid : str, optional
        Registered name of the source grid, by default ``latlon-0.25deg``.
    method : str, optional
        Registered regridding method, by default ``bilinear`` (what the
        model's own ``default_sources()`` uses).
    hrrr_lat_lim : Sequence[int], optional
        Model window along the HRRR ``y`` axis, by default the v1 window.
    hrrr_lon_lim : Sequence[int], optional
        Model window along the HRRR ``x`` axis, by default the v1 window.
    **options : Any
        Keyword arguments of the regridder.

    Returns
    -------
    RegriddedSource
        ``source`` regridded onto the model grid.
    """
    grid = stormcast_grid(hrrr_lat_lim, hrrr_lon_lim)
    return RegriddedSource(
        source, resolve_regridder(source_grid, grid, method, **options)
    )


def stormcast_window(
    source: Any,
    hrrr_lat_lim: Sequence[int] = STORMCAST_LAT_LIM,
    hrrr_lon_lim: Sequence[int] = STORMCAST_LON_LIM,
) -> RegriddedSource:
    """Crop a full-grid HRRR source to the StormCast window.

    The model window is an exact sub-grid of ``hrrr``, so a nearest-neighbour
    map between the two is a pure gather and values pass through unchanged.
    Use it for truth (``verification_source``) when the scorer compares the
    model output against a source returning the whole HRRR grid.

    Parameters
    ----------
    source : DataSource
        Source on the full ``hrrr`` grid (for example ``HRRR``).
    hrrr_lat_lim : Sequence[int], optional
        Model window along the HRRR ``y`` axis, by default the v1 window.
    hrrr_lon_lim : Sequence[int], optional
        Model window along the HRRR ``x`` axis, by default the v1 window.

    Returns
    -------
    RegriddedSource
        ``source`` cropped to the model grid.
    """
    grid = stormcast_grid(hrrr_lat_lim, hrrr_lon_lim)
    return RegriddedSource(source, resolve_regridder("hrrr", grid, "nearest"))
