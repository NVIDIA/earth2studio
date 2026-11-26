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
import hashlib
import os
import pathlib
import shutil
import uuid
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
from earth2studio.lexicon import GFSLexicon
from earth2studio.utils.type import LeadTimeArray, TimeArray, VariableArray

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)


class GFS:
    """The global forecast service (GFS) initial state data source provided on an
    equirectangular grid. GFS is a weather forecast model developed by NOAA. This data
    source is provided on a 0.25 degree lat lon grid at 6-hour intervals spanning from
    Jan 1st 2021 to present date.

    Parameters
    ----------
    source: str, optional
        Data store location to pull from. Options are [aws, ncep], by default aws
    cache : bool, optional
        Cache data source on local memory, by default True
    verbose : bool, optional
        Print download progress, by default True
    async_timeout : int, optional
        Time in sec after which download will be cancelled if not finished successfully,
        by default 600
    async_workers : int, optional
        Maximum number of concurrent downloads. By default None, which autoscales
        to the number of download tasks (capped at 64)
    retries : int, optional
        Number of retries for each download task on transient errors, by default 3

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    This data source fetches the initial state of GFS. The derived ``tp06`` variable
    uses the preceding cycle's six-hour forecast accumulation ending at the requested
    time, in metres. See [`GFS_FX`][earth2studio.data.GFS_FX] for forecast lead times.

    Note
    ----
    Temporal statistics: ``mean``, ``sum``, ``min`` and ``max`` at six-hourly
    cadence (see the time statistics spec). ``tp`` is a running bucket that resets
    every six hours, so do not sum it; use ``tp06``.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://registry.opendata.aws/noaa-gfs-bdp-pds/
    - https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs.php

    Badges
    ------
    region:global dataclass:analysis dataset:gfs product:wind product:precip product:temp product:atmos provider:noaa
    """

    GFS_BUCKET_NAME = "noaa-gfs-bdp-pds"
    MAX_BYTE_SIZE = 5000000

    GFS_LAT = np.linspace(90, -90, 721)
    GFS_LON = np.linspace(0, 359.75, 1440)
    lexicon = GFSLexicon

    def __init__(
        self,
        source: str = "aws",
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        async_workers: int | None = None,
        retries: int = 3,
    ):
        self._cache = cache
        self._verbose = verbose
        self._async_workers = async_workers
        self._retries = retries
        self._tmp_cache_hash: str | None = None
        self._inflight_downloads: dict[str, asyncio.Future[str]] = {}
        # Limits for merging byte ranges into one request, defaults if empty
        self._range_merge: dict[str, int] = {}

        self.store: ObjectStore | None = None
        if source == "aws":
            self.uri_prefix = "noaa-gfs-bdp-pds"
            self._store_url = f"s3://{self.GFS_BUCKET_NAME}"

            # To update search "gfs." at https://noaa-gfs-bdp-pds.s3.amazonaws.com/index.html
            # They are slowly adding more data
            def _range(time: datetime) -> None:
                if time < datetime(year=2021, month=1, day=1):
                    raise ValueError(
                        f"Requested date time {time} needs to be after January 1st, 2021 for GFS on AWS"
                    )

            self._history_range = _range
        elif source == "ncep":
            # NOMADS HTTPS mirror of the NCEP production feed, supports the
            # ranged GETs obstore's HTTPStore issues for byte-range fetches
            # https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/
            self.uri_prefix = "pub/data/nccf/com/gfs/prod/"
            self._store_url = "https://nomads.ncep.noaa.gov"
            # NOMADS limits the request rate: prefer few, larger merged requests
            self._range_merge = {"max_gap": 2**20, "max_span": 16 * 2**20}

            def _range(time: datetime) -> None:
                if time + timedelta(days=10) < datetime.today():
                    raise ValueError(
                        f"Requested date time {time} needs to be within past 10 days for GFS NCEP source"
                    )

            self._history_range = _range
        else:
            raise ValueError(f"Invalid GFS source {source}")

        self.async_timeout = async_timeout

    async def _async_init(self) -> None:
        """Async initialization of the object store

        Note
        ----
        Unlike async fsspec filesystems, obstore stores are event-loop
        independent and could be built in ``__init__``; kept as a lazy async
        method to preserve the initialization seam.
        """
        self.store = obstore_store_from_url(
            self._store_url,
            max_pool_connections=self._async_workers or 64,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve GFS initial state / analysis data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the GFS lexicon.

        Returns
        -------
        xr.DataArray
            GFS weather data array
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
            return. Must be in the GFS lexicon.

        Returns
        -------
        xr.DataArray
            GFS weather data array
        """
        # Lazily initialize the object store on first use
        if self.store is None:
            await self._async_init()

        time, variable = prep_data_inputs(time, variable)
        # Create cache dir if doesnt exist
        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Make sure input time is valid
        self._validate_time(time)

        # Note, this could be more memory efficient and avoid pre-allocation of the array
        # but this is much much cleaner to deal with, compared to something seen in the
        # NCAR data source.
        xr_array = xr.DataArray(
            data=np.full(
                (len(time), 1, len(variable), len(self.GFS_LAT), len(self.GFS_LON)),
                np.nan,
            ),
            dims=["time", "lead_time", "variable", "lat", "lon"],
            coords={
                "time": time,
                "lead_time": [timedelta(hours=0)],
                "variable": variable,
                "lat": self.GFS_LAT,
                "lon": self.GFS_LON,
            },
        )

        times = np.asarray(time, dtype="datetime64[ns]")
        plain, stats, attrs = plan_statistics(
            variable,
            times,
            np.timedelta64(6, "h"),
            self.lexicon.TIME_STATISTICS,
            validate=self._validate_time,
            source=type(self).__name__,
            verbose=self._verbose,
        )

        def analysis_sample(t: datetime, v: str) -> tuple[datetime, timedelta, str]:
            """Forecast sample holding the analysis (lead zero) field valid at ``t``"""
            # tp06 at an analysis time is the six hour forecast of the previous cycle
            self._validate_time([t - timedelta(hours=6) if v == "tp06" else t])
            if v == "tp06":
                return t - timedelta(hours=6), timedelta(hours=6), v
            return t, timedelta(hours=0), v

        async def fetch_analysis(t: datetime, v: str) -> np.ndarray:
            """Analysis (lead zero) field valid at ``t``"""
            return await self._fetch_sample(*analysis_sample(t, v))

        async def fetch_plain(job: tuple[int, int, str]) -> None:
            """Write one plain variable of one time into the output"""
            i, k, v = job
            xr_array[i, 0, k] = await fetch_analysis(time[i], v)

        jobs = [(i, k, v) for k, v in plain for i in range(len(time))]
        # Start downloading the grib messages of all jobs with few merged requests,
        # the jobs then await the request holding their message
        await self._prefetch([analysis_sample(time[i], v) for i, _, v in jobs])
        await map_with_concurrency(
            jobs,
            fetch_plain,
            async_workers=self._async_workers,
            task_timeout=120.0,
            desc="Fetching GFS data",
            verbose=self._verbose,
        )
        await reduce_statistics(
            xr_array.values[:, 0],
            stats,
            lambda t, v: fetch_analysis(as_datetime(t), v),
            async_workers=self._async_workers,
            desc="Fetching GFS statistics",
            verbose=self._verbose,
        )
        xr_array.attrs.update(attrs)

        return with_grid_metadata(xr_array.isel(lead_time=0), "latlon-0.25deg")

    def _lookup_record(
        self,
        index_file: dict[str, tuple[int, int]],
        v: str,
        t: datetime,
        lt: timedelta,
        warn: bool = True,
    ) -> tuple[int, int, Callable] | None:
        """Find the grib byte range and modifier of a variable in an index file

        Parameters
        ----------
        index_file : dict[str, tuple[int, int]]
            Parsed grib index of one (time, lead time) file
        v : str
            Earth2Studio variable name
        t : datetime
            Forecast initialization time
        lt : timedelta
            Forecast lead time
        warn : bool, optional
            Log a warning when the variable or its record is unknown, by default True

        Returns
        -------
        tuple[int, int, Callable] | None
            Byte offset, byte length and modifier, None if the record is missing
        """
        # --8<-- [start:gfs-lexicon-lookup]
        try:
            gfs_name, modifier = GFSLexicon[v]
        except KeyError:
            if warn:
                logger.warning(f"variable id {v} not found in GFS lexicon, good luck")
            gfs_name = v

            def modifier(x: np.array) -> np.array:
                """Modify data (if necessary)."""
                return x

        lead_hour = int(lt.total_seconds() // 3600)
        if v == "tp06":
            # Only a matching six-hour record can satisfy this label directly.
            gfs_name = f"{gfs_name}::{lead_hour - 6}-{lead_hour} hour acc fcst"
        elif v == "tp" and lead_hour > 0:
            # GFS restarts precipitation accumulation every six hours. For
            # leads 1-6, duplicate descriptions resolve to the first (recent
            # accumulation window) record in the index.
            start_hour = 6 * ((lead_hour - 1) // 6)
            gfs_name = f"{gfs_name}::{start_hour}-{lead_hour} hour acc fcst"

        byte_offset = None
        byte_length = None
        for key, value in index_file.items():
            if gfs_name in key:
                byte_offset = value[0]
                byte_length = value[1]
                break

        if byte_length is None or byte_offset is None:
            if warn:
                logger.warning(
                    f"Variable {v} not found in index file for time {t} at {lt}, values will be unset"
                )
            return None
        # --8<-- [end:gfs-lexicon-lookup]
        return byte_offset, byte_length, modifier

    async def _fetch_field(
        self, time: datetime, lead_time: timedelta, v: str
    ) -> np.ndarray:
        """Fetch one variable of one grib file, NaN if the record is missing"""
        index = await self._fetch_index(self._grib_index_uri(time, lead_time))
        found = self._lookup_record(index, v, time, lead_time)
        if found is None:
            return np.full((len(self.GFS_LAT), len(self.GFS_LON)), np.nan)
        offset, length, modifier = found
        return await async_retry(
            self.fetch_array,
            self._grib_uri(time, lead_time),
            offset,
            length,
            modifier,
            retries=self._retries,
            backoff=1.0,
            task_timeout=60.0,
            exceptions=(OSError, IOError, TimeoutError, ConnectionError),
        )

    def _sample_fields(
        self, time: datetime, lead_time: timedelta, v: str
    ) -> list[tuple[datetime, timedelta, str, int]]:
        """Grib fields that make up one sample of a forecast initialized at ``time``.

        ``tp06`` is the trailing six hour total. GFS accumulates in buckets that
        restart every six hours, so at leads that are not a multiple of six it is
        rebuilt from buckets: P(6,7) + P(0,6) - P(0,1) is the total at lead 7.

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
        list[tuple[datetime, timedelta, str, int]]
            Initialization time, lead time and variable of each field, with the
            sign (1 or -1) the field enters the sample with
        """
        hours = int(lead_time.total_seconds() // 3600)
        if v == "tp06" and hours < 6:
            raise ValueError("GFS tp06 requires lead times of at least 6 hours")
        if v != "tp06" or hours % 6 == 0:
            return [(time, lead_time, v, 1)]
        whole = timedelta(hours=6 * ((hours - 1) // 6))
        return [
            (time, lead_time, "tp", 1),
            (time, whole, "tp", 1),
            (time, lead_time - timedelta(hours=6), "tp", -1),
        ]

    async def _fetch_sample(
        self, time: datetime, lead_time: timedelta, v: str
    ) -> np.ndarray:
        """Fetch one field of a forecast initialized at ``time``, see ``_sample_fields``"""
        out: np.ndarray | None = None
        for t, lt, name, sign in self._sample_fields(time, lead_time, v):
            values = await self._fetch_field(t, lt, name)
            if out is None:
                out = values
            elif sign > 0:
                out += values
            else:
                out -= values
        return out  # type: ignore[return-value]

    async def _prefetch(
        self, samples: Sequence[tuple[datetime, timedelta, str]]
    ) -> list[asyncio.Future[str]]:
        """Start downloading the grib messages of many samples with few requests.

        Resolves every sample to the byte ranges of its grib messages, then starts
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
        fields = {
            field[:3] for sample in samples for field in self._sample_fields(*sample)
        }
        files = sorted({(t, lt) for t, lt, _ in fields})
        workers = resolve_async_workers(self._async_workers, len(fields))
        semaphore = asyncio.Semaphore(workers)

        async def fetch_index(t: datetime, lt: timedelta) -> dict[str, tuple[int, int]]:
            async with semaphore:
                return await self._fetch_index(self._grib_index_uri(t, lt))

        indexes = dict(
            zip(files, await gather_settled(*(fetch_index(*f) for f in files)))
        )
        ranges: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for t, lt, v in fields:
            found = self._lookup_record(indexes[(t, lt)], v, t, lt, warn=False)
            if found is not None:
                ranges[self._grib_uri(t, lt)].add(found[:2])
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
        """Fetch GFS data array. This will first fetch the index file to get byte range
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
            GFS array for given time and lead time
        """
        logger.debug(f"Fetching GFS grib file: {grib_uri} {byte_offset}-{byte_length}")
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
        """Verify if date time is valid for GFS based on offline knowledge

        Parameters
        ----------
        times : list[datetime]
            list of date times to fetch data
        """
        for time in times:
            if not (time - datetime(1900, 1, 1)).total_seconds() % 21600 == 0:
                raise ValueError(
                    f"Requested date time {time} needs to be 6 hour interval for GFS"
                )
            # Check history range for given source
            self._history_range(time)

    async def _fetch_index(self, index_uri: str) -> dict[str, tuple[int, int]]:
        """Fetch GFS atmospheric index file

        Parameters
        ----------
        index_uri : str
            URI to grib index file to download

        Returns
        -------
        dict[str, tuple[int, int]]
            Dictionary of GFS vairables (byte offset, byte length)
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
        # Note we actually drop the last variable here (Vertical Speed Shear)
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

        # Pop place holder
        return index_table

    async def _fetch_remote_file(
        self, path: str, byte_offset: int = 0, byte_length: int | None = None
    ) -> str:
        """Fetches remote file into cache"""
        # Hash the bucket-prefixed path (not the store-relative key) so warm
        # caches populated before the obstore migration remain valid
        sha = hashlib.sha256((path + str(byte_offset)).encode())
        filename = sha.hexdigest()

        if self.store is None:
            raise ValueError("Object store is not initialized")

        # aws paths are bucket-prefixed; ncep paths are already store-relative
        key = path.removeprefix(self.GFS_BUCKET_NAME + "/")

        # Concurrent samples (e.g. tp06 at neighbouring leads) can request the same
        # byte range. Share one in-flight download per cache file; the cache file
        # itself is published atomically so readers never see a partial file.
        store = self.store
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
            path.removeprefix(self.GFS_BUCKET_NAME + "/"),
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

    def _grib_uri(self, time: datetime, lead_time: timedelta) -> str:
        """Generates the URI for GFS grib files"""
        lead_hour = int(lead_time.total_seconds() // 3600)
        file_name = f"gfs.{time.year}{time.month:0>2}{time.day:0>2}/{time.hour:0>2}"
        if time < datetime(2021, 3, 22, 12):
            file_name = os.path.join(
                file_name, f"gfs.t{time.hour:0>2}z.pgrb2.0p25.f{lead_hour:03d}"
            )
        else:
            file_name = os.path.join(
                file_name, f"atmos/gfs.t{time.hour:0>2}z.pgrb2.0p25.f{lead_hour:03d}"
            )
        return os.path.join(self.uri_prefix, file_name)

    def _grib_index_uri(self, time: datetime, lead_time: timedelta) -> str:
        """Generates the URI for GFS index grib files"""
        # https://www.nco.ncep.noaa.gov/pmb/products/gfs/
        lead_hour = int(lead_time.total_seconds() // 3600)
        file_name = f"gfs.{time.year}{time.month:0>2}{time.day:0>2}/{time.hour:0>2}"
        # Directory structure changed March 22, 2021 at 12z
        if time < datetime(2021, 3, 22, 12):
            file_name = os.path.join(
                file_name, f"gfs.t{time.hour:0>2}z.pgrb2.0p25.f{lead_hour:03d}.idx"
            )
        else:
            file_name = os.path.join(
                file_name,
                f"atmos/gfs.t{time.hour:0>2}z.pgrb2.0p25.f{lead_hour:03d}.idx",
            )
        return os.path.join(self.uri_prefix, file_name)

    @property
    def cache(self) -> str:
        """Return appropriate cache location."""
        cache_location = os.path.join(datasource_cache_root(), "gfs")
        if not self._cache:
            if self._tmp_cache_hash is None:
                # First access for temp cache: create a random suffix to avoid collisions
                self._tmp_cache_hash = uuid.uuid4().hex[:8]
            cache_location = os.path.join(
                cache_location, f"tmp_gfs_{self._tmp_cache_hash}"
            )
        return cache_location

    @classmethod
    def available(
        cls,
        time: datetime | np.datetime64,
    ) -> bool:
        """Checks if given date time is avaliable in the GFS object store. Uses S3 store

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

        store = obstore_store_from_url(f"s3://{cls.GFS_BUCKET_NAME}")
        # Object store directory for given time
        # Should contain two keys: atmos and wave
        prefix = f"gfs.{time.year}{time.month:0>2}{time.day:0>2}/{time.hour:0>2}/"
        # obs.list yields chunks (lists) of entries; one entry proves existence
        chunk: list = next(iter(obs.list(store, prefix=prefix, chunk_size=1)), [])

        return len(chunk) > 0


class GFS_FX(GFS):
    """The global forecast service (GFS) forecast source provided on an equirectangular
    grid. GFS is a weather forecast model developed by NOAA. This data source is on a
    0.25 degree lat lon grid at 6-hour intervals spanning from Feb 26th 2021 to present
    date. Each forecast provides hourly predictions up to 16 days (384 hours).

    ``tp06`` is the trailing six-hour precipitation total in metres, reconstructed
    across accumulation-bucket resets within the same forecast initialization.
    All requested ``tp06`` sample lead times must be at least six hours.

    Note
    ----
    Temporal statistics: ``mean``, ``sum``, ``min`` and ``max`` at hourly lead-time
    cadence (see the time statistics spec). ``tp`` is a running bucket that resets
    every six hours, so do not sum it; use ``tp06``.

    Parameters
    ----------
    source: str, optional
        Data store location to pull from. Options are [aws, ncep], by default aws
    cache : bool, optional
        Cache data source on local memory, by default True
    verbose : bool, optional
        Print download progress, by default True

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://registry.opendata.aws/noaa-gfs-bdp-pds/
    - https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs.php

    Badges
    ------
    region:global dataclass:simulation dataset:gfs product:wind product:precip product:temp product:atmos provider:noaa
    """

    def __call__(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve GFS forecast data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the GFS lexicon.

        Returns
        -------
        xr.DataArray
            GFS weather data array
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
            return. Must be in the GFS lexicon.

        Returns
        -------
        xr.DataArray
            GFS weather data array
        """
        # Lazily initialize the object store on first use
        if self.store is None:
            await self._async_init()

        time, lead_time, variable = prep_forecast_inputs(time, lead_time, variable)
        # Create cache dir if doesnt exist
        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Make sure input time is valid
        self._validate_time(time)
        self._validate_leadtime(lead_time)

        # Note, this could be more memory efficient and avoid pre-allocation of the array
        # but this is much much cleaner to deal with, compared to something seen in the
        # NCAR data source.
        xr_array = xr.DataArray(
            data=np.full(
                (
                    len(time),
                    len(lead_time),
                    len(variable),
                    len(self.GFS_LAT),
                    len(self.GFS_LON),
                ),
                np.nan,
            ),
            dims=["time", "lead_time", "variable", "lat", "lon"],
            coords={
                "time": time,
                "lead_time": lead_time,
                "variable": variable,
                "lat": self.GFS_LAT,
                "lon": self.GFS_LON,
            },
        )

        leads = np.asarray(lead_time, dtype="timedelta64[ns]")
        plain, stats, attrs = plan_statistics(
            variable,
            leads,
            np.timedelta64(1, "h"),
            self.lexicon.TIME_STATISTICS,
            validate=self._validate_leadtime,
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
            desc="Fetching GFS data",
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
                desc="Fetching GFS statistics",
                verbose=self._verbose,
            )
        xr_array.attrs.update(attrs)

        return with_grid_metadata(xr_array, "latlon-0.25deg")

    @classmethod
    def _validate_leadtime(cls, lead_times: list[timedelta]) -> None:
        """Verify if lead time is valid for GFS based on offline knowledge

        Parameters
        ----------
        lead_times : list[timedelta]
            list of lead times to fetch data
        """
        for delta in lead_times:
            if not delta.total_seconds() % 3600 == 0:
                raise ValueError(
                    f"Requested lead time {delta} needs to be 1 hour interval for GFS"
                )
            # To update search "gfs." at https://noaa-gfs-bdp-pds.s3.amazonaws.com/index.html
            # They are slowly adding more data
            hours = int(delta.total_seconds() // 3600)
            if hours > 384 or hours < 0:
                raise ValueError(
                    f"Requested lead time {delta} can only be a max of 384 hours for GFS"
                )
