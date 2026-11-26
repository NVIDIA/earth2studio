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
import functools
import hashlib
import os
import pathlib
import shutil
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone

import numpy as np
import obstore as obs
import xarray as xr
from loguru import logger
from obstore.store import ObjectStore
from tqdm.asyncio import tqdm

from earth2studio.data.utils import (
    _sync_async,
    as_datetime,
    as_timedelta,
    async_retry,
    cancellable_to_thread,
    datasource_cache_root,
    decode_grib_message,
    fetch_once,
    gather_settled,
    map_with_concurrency,
    obstore_fetch_to_cache,
    obstore_prefetch_ranges_to_cache,
    obstore_store_from_url,
    plan_statistics,
    prep_data_inputs,
    prep_forecast_inputs,
    reduce_statistics,
    resolve_async_workers,
)
from earth2studio.grids import with_grid_metadata
from earth2studio.lexicon import HRRRFXLexicon, HRRRLexicon
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import LeadTimeArray, TimeArray, VariableArray

try:
    import pyproj
except ImportError:
    OptionalDependencyFailure("data")
    pyproj = None

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)


@check_optional_dependencies()
class HRRR:
    """High-Resolution Rapid Refresh (HRRR) data source provides hourly North-American
    weather analysis data developed by NOAA (used to initialize the HRRR forecast
    model). This data source is provided on a Lambert conformal 3km grid at 1-hour
    intervals. The spatial dimensionality of HRRR data is [1059, 1799].

    The `x` and `y` coordinates of the resulting `DataArray` are the native
    coordinates of the HRRR model. The corresponding CRS can be set up with cartopy:

    ```python
    import cartopy.crs as ccrs

    proj_hrrr = ccrs.LambertConformal(
        central_longitude=262.5,
        central_latitude=38.5,
        standard_parallels=(38.5, 38.5),
        globe=ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229),
    )

    ```
    Note
    ----
    Temporal statistics: ``mean``, ``sum``, ``min`` and ``max`` at hourly cadence
    (see the time statistics spec). ``tp`` is the lead-0 record, not an hourly
    accumulation; use :py:class:`HRRR_FX` for precipitation totals.

    Parameters
    ----------
    source : str, optional
        Data source to use ('aws', 'google', 'azure', 'nomads'), by default 'aws'
    max_workers : int, optional
        Deprecated, has no effect. Kept for API compatibility, by default 24
    cache : bool, optional
        Cache data source on local memory, by default True
    verbose : bool, optional
        Print download progress, by default True
    async_timeout : int, optional
        Time in sec after which download will be cancelled if not finished successfully,
        by default 600
    async_workers : int, optional
        Maximum number of concurrent downloads. By default None, which autoscales to
        the number of download tasks (capped at 64)
    retries : int, optional
        Number of retries for each download task on transient errors, by default 3

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://www.nco.ncep.noaa.gov/pmb/products/hrrr/
    - https://rapidrefresh.noaa.gov/hrrr/
    - https://aws.amazon.com/marketplace/pp/prodview-yd5ydptv3vuz2#resources
    - https://hrrrzarr.s3.amazonaws.com/index.html
    - https://console.cloud.google.com/marketplace/product/noaa-public/hrrr

    Badges
    ------
    region:na dataclass:analysis dataset:hrrr product:wind product:precip product:temp product:atmos product:radar provider:noaa
    """

    HRRR_BUCKET_NAME = "noaa-hrrr-bdp-pds"
    HRRR_BUCKET_ANON = True  # S3 / GCS anon access
    MAX_BYTE_SIZE = 5000000

    # Native LCC coordinates from the HRRR Zarr archive managed by the University of Utah
    # https://registry.opendata.aws/noaa-hrrr-pds/
    # https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html
    HRRR_X = np.linspace(-2697520.1425219304, 2696479.8574780696, 1799, endpoint=True)
    HRRR_Y = np.linspace(-1587306.1525566636, 1586693.8474433364, 1059, endpoint=True)

    def __init__(
        self,
        source: str = "aws",
        max_workers: int = 24,
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        async_workers: int | None = None,
        retries: int = 3,
    ):
        self._source = source
        self._cache = cache
        self._verbose = verbose
        self._max_workers = max_workers
        self._async_workers = async_workers
        self._retries = retries

        self.lexicon = HRRRLexicon
        self.async_timeout = async_timeout

        if self._source == "aws":
            self.uri_prefix = self.HRRR_BUCKET_NAME

            # To update look at https://aws.amazon.com/marketplace/pp/prodview-yd5ydptv3vuz2#resources
            def _range(time: datetime) -> None:
                # sfc goes back to 2016 for anl, limit based on pressure
                # frst starts on on the same date pressure starts
                if time < datetime(year=2018, month=7, day=12, hour=13):
                    raise ValueError(
                        f"Requested date time {time} needs to be after July 12th, 2018 13:00 for HRRR"
                    )

            self._history_range = _range
        elif self._source == "google":
            self.uri_prefix = "high-resolution-rapid-refresh"

            # To update look at https://console.cloud.google.com/marketplace/product/noaa-public/hrrr
            # Needs confirmation
            def _range(time: datetime) -> None:
                # sfc goes back to 2016 for anl, limit based on pressure
                # frst starts on on the same date pressure starts
                if time < datetime(year=2018, month=7, day=12, hour=13):
                    raise ValueError(
                        f"Requested date time {time} needs to be after July 12th, 2018 13:00 for HRRR"
                    )

            self._history_range = _range
        elif self._source == "azure":
            raise NotImplementedError(
                "Azure data source not implemented yet, open an issue if needed"
            )
        elif self._source == "nomads":
            # https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/
            self.uri_prefix = (
                "https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/"
            )

            def _range(time: datetime) -> None:
                if time + timedelta(days=2) < datetime.today():
                    raise ValueError(
                        f"Requested date time {time} needs to be within past 2 days for HRRR nomads source"
                    )

            self._history_range = _range
        else:
            raise ValueError(f"Invalid HRRR source {self._source}")

        # Object store is lazily initialized on first call
        self.store: ObjectStore | None = None
        self._inflight_downloads: dict[str, asyncio.Future[str]] = {}
        # Limits for merging byte ranges into one request, defaults if empty.
        # NOMADS limits the request rate: prefer few, larger merged requests
        self._range_merge: dict[str, int] = (
            {"max_gap": 2**20, "max_span": 16 * 2**20} if source == "nomads" else {}
        )

    async def _async_init(self) -> None:
        """Async initialization of the object store

        Note
        ----
        Unlike async fsspec filesystems, obstore stores are event-loop
        independent and could be built in ``__init__``; kept as a lazy async
        method to preserve the initialization seam.
        """
        if self._source == "aws":
            store_url = f"s3://{self.HRRR_BUCKET_NAME}"
        elif self._source == "google":
            store_url = f"gs://{self.uri_prefix}"
        else:  # nomads
            store_url = self.uri_prefix.rstrip("/")
        self.store = obstore_store_from_url(
            store_url,
            anonymous=self.HRRR_BUCKET_ANON,
            max_pool_connections=self._async_workers or 64,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve HRRR analysis data (lead time 0)

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the HRRR lexicon.

        Returns
        -------
        xr.DataArray
            HRRR weather data array
        """
        try:
            xr_array = _sync_async(
                self.fetch, time, variable, timeout=self.async_timeout
            )
        finally:
            # Delete cache if needed
            if not self._cache:
                shutil.rmtree(self.cache, ignore_errors=True)

        return xr_array

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Async function to get data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the HRRR lexicon.

        Returns
        -------
        xr.DataArray
            HRRR weather data array
        """
        # Lazily initialize the object store on first use
        if self.store is None:
            await self._async_init()

        time, variable = prep_data_inputs(time, variable)
        # Create cache dir if doesnt exist
        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Make sure input time is valid
        self._validate_time(time)

        # Native HRRR grid coordinates (y, x, lat, lon) from the registered grid spec
        grid_coords = {"y": self.HRRR_Y, "x": self.HRRR_X}
        # Note, this could be more memory efficient and avoid pre-allocation of the array
        # but this is much much cleaner to deal with
        xr_array = xr.DataArray(
            data=np.full(
                (
                    len(time),
                    1,
                    len(variable),
                    len(self.HRRR_Y),
                    len(self.HRRR_X),
                ),
                np.nan,
            ),
            dims=["time", "lead_time", "variable", "y", "x"],
            coords={
                "time": time,
                "lead_time": [timedelta(hours=0)],
                "variable": variable,
            },
        ).assign_coords(grid_coords)
        xr_array = with_grid_metadata(xr_array, "hrrr-conus-3km")

        times = np.asarray(time, dtype="datetime64[ns]")
        plain, stats, attrs = plan_statistics(
            variable,
            times,
            np.timedelta64(1, "h"),
            self.lexicon.TIME_STATISTICS,
            validate=self._validate_time,
            source=type(self).__name__,
            verbose=self._verbose,
        )

        async def fetch_plain(job: tuple[int, int, str]) -> None:
            """Write one plain variable of one time into the output"""
            i, k, v = job
            xr_array[i, 0, k] = await self._fetch_sample(time[i], timedelta(0), v)

        jobs = [(i, k, v) for k, v in plain for i in range(len(time))]
        # Start downloading the grib messages of all jobs with few merged requests,
        # the jobs then await the request holding their message
        await self._prefetch([(time[i], timedelta(0), v) for i, _, v in jobs])
        await map_with_concurrency(
            jobs,
            fetch_plain,
            async_workers=self._async_workers,
            task_timeout=120.0,
            desc="Fetching HRRR data",
            verbose=self._verbose,
        )
        await reduce_statistics(
            xr_array.values[:, 0],
            stats,
            lambda t, v: self._fetch_sample(as_datetime(t), timedelta(0), v),
            async_workers=self._async_workers,
            desc="Fetching HRRR statistics",
            verbose=self._verbose,
        )
        xr_array.attrs.update(attrs)

        xr_array = xr_array.isel(lead_time=0)
        del xr_array.coords["lead_time"]
        return xr_array

    def _record_key(self, lead_time: timedelta, v: str) -> tuple[str, str, Callable]:
        """Grib product, index key and modifier of a variable at a lead time

        Parameters
        ----------
        lead_time : timedelta
            Forecast lead time
        v : str
            Earth2Studio variable name

        Returns
        -------
        tuple[str, str, Callable]
            HRRR product holding the variable, key identifying its record in
            the grib index of that product and the modifier of its values
        """
        try:
            hrrr_name_str, modifier = self.lexicon[v]  # type: ignore
        except KeyError:
            logger.error(f"variable id {v} not found in HRRR lexicon")
            raise
        product, variable_name, level, forecastvld, index_key = (
            hrrr_name_str.split("::") + ["", ""]
        )[:5]
        hours = int(lead_time.total_seconds() // 3600)

        # Create index key to find byte range
        hrrr_key = f"{variable_name}::{level}"
        if forecastvld:
            hrrr_key = f"{hrrr_key}::{forecastvld}"
        elif hours == 0:
            hrrr_key = f"{hrrr_key}::anl"
        else:
            hrrr_key = f"{hrrr_key}::{hours:d} hour fcst"
        if index_key and index_key.isnumeric():
            hrrr_key = index_key
        # Special case: accumulated precipitation has its own window naming
        if variable_name == "APCP":
            accumulation = (
                "0-0 day acc fcst"
                if hours == 0
                else f"{hours - 1:d}-{hours:d} hour acc fcst"
            )
            hrrr_key = f"{variable_name}::{level}::{accumulation}"
        return product, hrrr_key, modifier

    async def _fetch_sample(
        self, time: datetime, lead_time: timedelta, v: str
    ) -> np.ndarray:
        """Fetch one variable of one grib file, NaN if the record is missing

        Parameters
        ----------
        time : datetime
            Forecast initialization time
        lead_time : timedelta
            Forecast lead time
        v : str
            Earth2Studio variable name

        Returns
        -------
        np.ndarray
            HRRR field on the native grid
        """
        product, hrrr_key, modifier = self._record_key(lead_time, v)
        index = await self._fetch_index(self._grib_index_uri(time, lead_time, product))
        for key, (byte_offset, byte_length) in index.items():
            if hrrr_key in key:
                return await async_retry(
                    self.fetch_array,
                    self._grib_uri(time, lead_time, product),
                    byte_offset,
                    byte_length,
                    modifier,
                    retries=self._retries,
                    backoff=1.0,
                    task_timeout=60.0,
                    exceptions=(OSError, IOError, TimeoutError, ConnectionError),
                )
        logger.warning(
            f"Variable {v} not found in index file for time {time} at {lead_time}, values will be unset"
        )
        return np.full((len(self.HRRR_Y), len(self.HRRR_X)), np.nan)

    async def _prefetch(
        self, samples: Sequence[tuple[datetime, timedelta, str]]
    ) -> list[asyncio.Future[str]]:
        """Start downloading the grib messages of many samples with few requests.

        Resolves every sample to the byte range of its grib message, then starts
        reading the ranges of each grib file with merged ranged requests into the
        same per message cache files ``_fetch_remote_file`` uses. The downloads
        are entered as in flight, so fetching a sample afterwards awaits the
        request holding its message instead of sending its own.

        Parameters
        ----------
        samples : Sequence[tuple[datetime, timedelta, str]]
            Initialization time, lead time and variable of each sample

        Returns
        -------
        list[asyncio.Future[str]]
            The started downloads, one per grib message
        """
        records = {(t, lt, *self._record_key(lt, v)[:2]) for t, lt, v in samples}
        files = sorted({record[:3] for record in records})
        workers = resolve_async_workers(self._async_workers, len(records))
        semaphore = asyncio.Semaphore(workers)

        async def fetch_index(
            t: datetime, lt: timedelta, product: str
        ) -> dict[str, tuple[int, int]]:
            async with semaphore:
                return await self._fetch_index(self._grib_index_uri(t, lt, product))

        indexes = dict(
            zip(files, await gather_settled(*(fetch_index(*f) for f in files)))
        )
        ranges: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for t, lt, product, hrrr_key in records:
            for key, byte_range in indexes[(t, lt, product)].items():
                if hrrr_key in key:
                    ranges[self._grib_uri(t, lt, product)].add(byte_range)
                    break
        # Object stores download faster with more streams in flight: merge
        # requests only as far as the worker count stays in use
        min_requests = (
            1 if self._range_merge else max(1, -(-workers // max(1, len(ranges))))
        )
        return [
            future
            for uri, byte_ranges in ranges.items()
            for future in self._prefetch_remote_ranges(
                uri, sorted(byte_ranges), semaphore, min_requests
            )
        ]

    async def fetch_array(
        self,
        grib_uri: str,
        byte_offset: int,
        byte_length: int,
        modifier: Callable,
    ) -> np.ndarray:
        """Fetch HRRR data array. This will first fetch the index file to get byte range
        of the needed data, fetch the respective grib files and lastly combining grib
        files into single data array.

        Parameters
        ----------
        time : datetime
            Date time to fetch
        lead_time : timedelta
            Forecast lead time to fetch
        variables : list[str]
            Variables to fetch

        Returns
        -------
        np.ndarray
            HRRR array for given time and lead time
        """
        logger.debug(f"Fetching HRRR grib file: {grib_uri} {byte_offset}-{byte_length}")
        # Download the grib file to cache
        grib_file = await self._fetch_remote_file(
            grib_uri,
            byte_offset=byte_offset,
            byte_length=byte_length,
        )
        # pygrib decode is blocking and GIL-bound; run in a thread with timeout
        values = await cancellable_to_thread(
            decode_grib_message, grib_file, timeout=30.0
        )
        return modifier(values)

    def _validate_time(self, times: list[datetime]) -> None:
        """Verify if date time is valid for HRRR based on offline knowledge

        Parameters
        ----------
        times : list[datetime]
            list of date times to fetch data
        """
        for time in times:
            if not (time - datetime(1900, 1, 1)).total_seconds() % 3600 == 0:
                raise ValueError(
                    f"Requested date time {time} needs to be 1 hour interval for HRRR"
                )
            # Check history range for given source
            self._history_range(time)

    async def _fetch_index(self, index_uri: str) -> dict[str, tuple[int, int]]:
        """Fetch HRRR atmospheric index file

        Parameters
        ----------
        index_uri : str
            URI to grib index file to download

        Returns
        -------
        dict[str, tuple[int, int]]
            Dictionary of HRRR vairables (byte offset, byte length)
        """
        # Grab index file
        try:
            index_file = await self._fetch_remote_file(index_uri)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"The specified data index, {index_uri}, does not exist. Data seems to be missing."
            )
        with open(index_file) as file:
            index_lines = [line.rstrip() for line in file]

        index_table = {}
        # Note we actually drop the last variable here because its easier (SBT114)
        # GEFS has a solution for this if needed that involves appending a dummy line
        # Example of row: "1:0:d=2021111823:REFC:entire atmosphere:795 min fcst:"
        for i, line in enumerate(index_lines[:-1]):
            lsplit = line.split(":")
            if len(lsplit) < 7:
                continue

            nlsplit = index_lines[i + 1].split(":")
            byte_length = int(nlsplit[1]) - int(lsplit[1])
            byte_offset = int(lsplit[1])
            key = f"{lsplit[0]}::{lsplit[3]}::{lsplit[4]}::{lsplit[5]}"
            if byte_length > self.MAX_BYTE_SIZE:
                raise ValueError(
                    f"Byte length, {byte_length}, of variable {key} larger than safe threshold of {self.MAX_BYTE_SIZE}"
                )

            index_table[key] = (byte_offset, byte_length)

        return index_table

    async def _fetch_remote_file(
        self, path: str, byte_offset: int = 0, byte_length: int | None = None
    ) -> str:
        """Fetches remote file into cache"""
        if self.store is None:
            raise ValueError("Object store is not initialized")

        # Hash the original prefixed uri (not the store-relative key) so warm
        # caches populated before the obstore migration remain valid
        sha = hashlib.sha256((path + str(byte_offset)).encode())
        filename = sha.hexdigest()

        # Strip the bucket / url prefix to get the store-relative key
        key = path.removeprefix(self.uri_prefix).lstrip("/")
        store = self.store
        # Index files are fetched once per variable, concurrently. Share one
        # in-flight download per cache file and publish it atomically, so a
        # concurrent reader never parses a half-written index.
        try:
            return await fetch_once(
                self._inflight_downloads,
                filename,
                lambda: obstore_fetch_to_cache(
                    store,
                    key,
                    self.cache,
                    byte_offset=byte_offset,
                    byte_length=byte_length,
                    cache_key=filename,
                    atomic=True,
                ),
            )
        except FileNotFoundError as e:
            logger.error(f"Failed to download file {path}, not found")
            raise e

    def _prefetch_remote_ranges(
        self,
        path: str,
        ranges: Sequence[tuple[int, int]],
        semaphore: asyncio.Semaphore | None = None,
        min_requests: int = 1,
    ) -> list[asyncio.Future[str]]:
        """Starts fetching byte ranges of a remote file into cache, merging requests

        Each range ends up in the cache file ``_fetch_remote_file`` uses for it and
        is in flight for ``_fetch_remote_file`` until then.

        Parameters
        ----------
        path : str
            Path of the remote file, as passed to ``_fetch_remote_file``
        ranges : Sequence[tuple[int, int]]
            Byte ranges to fetch as (offset, length) pairs
        semaphore : asyncio.Semaphore | None, optional
            Bounds the requests in flight, by default None
        min_requests : int, optional
            Number of requests to keep for this file when it has at least as many
            separate ranges, by default 1

        Returns
        -------
        list[asyncio.Future[str]]
            One future per range, resolving to its cache file
        """
        if self.store is None:
            raise ValueError("Object store is not initialized")
        return obstore_prefetch_ranges_to_cache(
            self.store,
            path.removeprefix(self.uri_prefix).lstrip("/"),
            ranges,
            self.cache,
            # Same cache file names as _fetch_remote_file
            cache_keys=[
                hashlib.sha256((path + str(offset)).encode()).hexdigest()
                for offset, _ in ranges
            ],
            semaphore=semaphore,
            min_requests=min_requests,
            retries=self._retries,
            task_timeout=120.0,
            inflight=self._inflight_downloads,
            **self._range_merge,
        )

    def _grib_uri(
        self, time: datetime, lead_time: timedelta, product: str = "wrfsfc"
    ) -> str:
        """Generates the URI for HRRR grib files"""
        lead_hour = int(lead_time.total_seconds() // 3600)
        file_name = f"hrrr.{time.year}{time.month:0>2}{time.day:0>2}/conus/"
        file_name = os.path.join(
            file_name, f"hrrr.t{time.hour:0>2}z.{product}f{lead_hour:02d}.grib2"
        )
        return os.path.join(self.uri_prefix, file_name)

    def _grib_index_uri(
        self, time: datetime, lead_time: timedelta, product: str
    ) -> str:
        """Generates the URI for HRRR index grib files"""
        # https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/
        lead_hour = int(lead_time.total_seconds() // 3600)
        file_name = f"hrrr.{time.year}{time.month:0>2}{time.day:0>2}/conus/"
        file_name = os.path.join(
            file_name, f"hrrr.t{time.hour:0>2}z.{product}f{lead_hour:02d}.grib2.idx"
        )
        return os.path.join(self.uri_prefix, file_name)

    @property
    def cache(self) -> str:
        """Return appropriate cache location."""
        cache_location = os.path.join(datasource_cache_root(), "hrrr")
        if not self._cache:
            cache_location = os.path.join(cache_location, "tmp_hrrr")
        return cache_location

    @classmethod
    def grid(cls) -> tuple[np.array, np.array]:
        """Generates the HRRR lambert conformal projection grid coordinates. Creates the
        HRRR grid using single parallel lambert conformal mapping

        Note
        ----
        For more information about the HRRR grid see:

        - https://ntrs.nasa.gov/api/citations/20160009371/downloads/20160009371.pdf

        Returns
        -------
        Returns:
            tuple: (lat, lon) in degrees
        """
        # a, b is radius of globe 6371229
        p1 = pyproj.CRS(
            "proj=lcc lon_0=262.5 lat_0=38.5 lat_1=38.5 lat_2=38.5 a=6371229 b=6371229"
        )
        p2 = pyproj.CRS("latlon")
        transformer = pyproj.Transformer.from_proj(p2, p1)
        itransformer = pyproj.Transformer.from_proj(p1, p2)

        # Start with getting grid bounds based on lat / lon box (SW-NW-NE-SE)
        # Reference seems a bit incorrect from the actual data, grabbed from S3 HRRR gribs
        # Perhaps cell points? IDK
        lat = np.array(
            [21.138123, 47.83862349881542, 47.84219502248866, 21.140546625419148]
        )
        lon = np.array(
            [237.280472, 225.90452026573686, 299.0828072281622, 287.71028150897075]
        )

        easting, northing = transformer.transform(lat, lon)
        E, N = np.meshgrid(
            np.linspace(easting[0], easting[2], 1799),
            np.linspace(northing[0], northing[1], 1059),
        )
        lat, lon = itransformer.transform(E, N)
        lon = np.where(lon < 0, lon + 360, lon)
        return lat, lon

    @classmethod
    def available(
        cls,
        time: datetime | np.datetime64,
    ) -> bool:
        """Checks if given date time is avaliable in the HRRR object store. Uses S3
        store

        Parameters
        ----------
        time : datetime | np.datetime64
            Date time to access

        Returns
        -------
        bool
            If date time is avaiable
        """
        if isinstance(time, np.datetime64):  # np.datetime64 -> datetime
            _unix = np.datetime64(0, "s")
            _ds = np.timedelta64(1, "s")
            time = datetime.fromtimestamp((time - _unix) / _ds, timezone.utc)

        store = obstore_store_from_url(
            f"s3://{cls.HRRR_BUCKET_NAME}", anonymous=cls.HRRR_BUCKET_ANON
        )
        # Object store key for given time
        # Just picking the first variable to look for
        file_name = f"hrrr.{time.year}{time.month:0>2}{time.day:0>2}/conus"
        file_name = f"{file_name}/hrrr.t{time.hour:0>2}z.wrfnatf00.grib2.idx"
        try:
            obs.head(store, file_name)
        except (FileNotFoundError, obs.exceptions.NotFoundError):
            return False
        return True


class HRRR_FX(HRRR):
    """High-Resolution Rapid Refresh (HRRR) forecast source provides a North-American
    weather forecasts with hourly forecast runs developed by NOAA. This forecast source
    has hourly forecast steps up to a lead time of 48 hours. Data is provided on a
    Lambert conformal 3km grid at 1-hour intervals. The spatial dimensionality of HRRR
    data is [1059, 1799].

    Note
    ----
    Temporal statistics: ``mean``, ``sum``, ``min`` and ``max`` at hourly lead-time
    cadence (see the time statistics spec). ``tp:sum:6h`` at lead ``L`` is the
    accumulation over the six hours ending at ``L``.

    Parameters
    ----------
    source : str, optional
        Data source to use ('aws', 'google', 'azure', 'nomads'), by default 'aws'
    max_workers : int, optional
        Deprecated, has no effect. Kept for API compatibility, by default 24
    cache : bool, optional
        Cache data source on local memory, by default True
    verbose : bool, optional
        Print download progress, by default True
    async_timeout : int, optional
        Time in sec after which download will be cancelled if not finished successfully,
        by default 600
    async_workers : int, optional
        Maximum number of concurrent downloads. By default None, which autoscales to
        the number of download tasks (capped at 64)
    retries : int, optional
        Number of retries for each download task on transient errors, by default 3

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    48 hour forecasts are provided on 6 hour intervals. 18 hour forecasts are generated
    hourly.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://www.nco.ncep.noaa.gov/pmb/products/hrrr/
    - https://rapidrefresh.noaa.gov/hrrr/
    - https://console.cloud.google.com/marketplace/product/noaa-public/hrrr

    Badges
    ------
    region:na dataclass:simulation dataset:hrrr product:wind product:precip product:temp product:atmos product:radar provider:noaa
    """

    def __init__(
        self,
        source: str = "aws",
        max_workers: int = 24,
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        async_workers: int | None = None,
        retries: int = 3,
    ):
        super().__init__(
            source=source,
            max_workers=max_workers,
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            async_workers=async_workers,
            retries=retries,
        )
        self.lexicon = HRRRFXLexicon  # type: ignore

    def __call__(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve HRRR forecast data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the HRRR lexicon.

        Returns
        -------
        xr.DataArray
            HRRR forecast data array
        """
        try:
            xr_array = _sync_async(
                self.fetch, time, lead_time, variable, timeout=self.async_timeout
            )
        finally:
            # Delete cache if needed
            if not self._cache:
                shutil.rmtree(self.cache, ignore_errors=True)

        return xr_array

    async def fetch(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Async function to get data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the HRRR FX lexicon.

        Returns
        -------
        xr.DataArray
            HRRR forecast data array
        """
        # Lazily initialize the object store on first use
        if self.store is None:
            await self._async_init()

        time, lead_time, variable = prep_forecast_inputs(time, lead_time, variable)
        # Create cache dir if doesnt exist
        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Make sure input time is valid
        self._validate_time(time)
        self._validate_leadtime(time, lead_time)

        # Native HRRR grid coordinates (y, x, lat, lon) from the registered grid spec
        grid_coords = {"y": self.HRRR_Y, "x": self.HRRR_X}
        # Note, this could be more memory efficient and avoid pre-allocation of the array
        # but this is much much cleaner to deal with, compared to something seen in the
        # NCAR data source.
        xr_array = xr.DataArray(
            data=np.full(
                (
                    len(time),
                    len(lead_time),
                    len(variable),
                    len(self.HRRR_Y),
                    len(self.HRRR_X),
                ),
                np.nan,
            ),
            dims=["time", "lead_time", "variable", "y", "x"],
            coords={
                "time": time,
                "lead_time": lead_time,
                "variable": variable,
            },
        ).assign_coords(grid_coords)
        xr_array = with_grid_metadata(xr_array, "hrrr-conus-3km")

        leads = np.asarray(lead_time, dtype="timedelta64[ns]")
        plain, stats, attrs = plan_statistics(
            variable,
            leads,
            np.timedelta64(1, "h"),
            self.lexicon.TIME_STATISTICS,
            validate=functools.partial(self._validate_leadtime, time),
            source=type(self).__name__,
            verbose=self._verbose,
        )

        async def fetch_plain(job: tuple[int, int, int, str]) -> None:
            """Write one plain variable of one time and lead into the output"""
            i, j, k, v = job
            xr_array[i, j, k] = await self._fetch_sample(time[i], lead_time[j], v)

        jobs = [
            (i, j, k, v)
            for k, v in plain
            for i in range(len(time))
            for j in range(len(lead_time))
        ]
        # Start downloading the grib messages of all jobs with few merged requests,
        # the jobs then await the request holding their message
        await self._prefetch([(time[i], lead_time[j], v) for i, j, _, v in jobs])
        await map_with_concurrency(
            jobs,
            fetch_plain,
            async_workers=self._async_workers,
            task_timeout=120.0,
            desc="Fetching HRRR data",
            verbose=self._verbose,
        )
        # Statistics reduce samples of one initialization time at a time, so equal
        # valid times of different forecasts never mix
        for i, t in enumerate(time):
            await reduce_statistics(
                xr_array.values[i],
                stats,
                lambda lt, v: self._fetch_sample(t, as_timedelta(lt), v),
                async_workers=self._async_workers,
                desc="Fetching HRRR statistics",
                verbose=self._verbose,
            )
        xr_array.attrs.update(attrs)

        return xr_array

    @classmethod
    def _validate_leadtime(
        cls, times: list[datetime], lead_times: list[timedelta]
    ) -> None:
        """Verify if lead time is valid for HRRR based on offline knowledge

        Parameters
        ----------
        lead_times : list[timedelta]
            list of lead times to fetch data
        """
        for time in times:
            for delta in lead_times:
                if not delta.total_seconds() % 3600 == 0:
                    raise ValueError(
                        f"Requested lead time {delta} needs to be 1 hour interval for HRRR"
                    )
                hours = int(delta.total_seconds() // 3600)
                # Note, one forecasts every 6 hours have 2 day lead times, others only have 18 hours
                if hours > 48 or hours < 0:
                    raise ValueError(
                        f"Requested lead time {delta} can only be between [0,48] hours for HRRR forecast"
                    )
                if (
                    not (time - datetime(1900, 1, 1)).total_seconds() % 21600 == 0
                    and hours > 18
                ):
                    raise ValueError(
                        f"Requested lead time {delta} can only be between [0,18] hours for HRRR forecast not on 6 hour interval {time}"
                    )
