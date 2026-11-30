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
import calendar
import hashlib
import os
import shutil
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import obstore as obs
import pandas as pd
import xarray as xr
from loguru import logger
from obstore.store import ObjectStore
from tqdm.asyncio import tqdm

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    cancellable_to_thread,
    datasource_cache_root,
    gather_with_concurrency,
    obstore_store_from_url,
    prep_data_inputs,
    resolve_async_workers,
)
from earth2studio.grids import with_grid_metadata
from earth2studio.lexicon import NCAR_ERA5Lexicon
from earth2studio.utils.type import TimeArray, VariableArray

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)


@dataclass
class NCARAsyncTask:
    """Small helper struct for Async tasks"""

    ncar_file_uri: str
    ncar_data_variable: str
    # Dictionary mapping time index -> time id
    ncar_time_indices: dict[int, np.datetime64]
    # Dictionary mapping level index -> varaible id
    ncar_level_indices: dict[int, str]
    # Time index mapping for time, only used for accum files atm
    ncar_meta: dict[int, dict[str, Any]]


class NCAR_ERA5:
    """ERA5 data provided by NSF NCAR via the AWS Open Data Sponsorship Program. ERA5
    is the fifth generation of the ECMWF global reanalysis and available on a 0.25
    degree WGS84 grid at hourly intervals spanning from 1940 to the present.

    Parameters
    ----------
    max_workers : int, optional
        Deprecated, retained for backwards compatibility. Use async_workers to
        control download concurrency, by default 24
    cache : bool, optional
            Cache data source on local memory, by default True
    verbose : bool, optional
        Print download progress, by default True
    async_timeout : int, optional
        Timeout in seconds for async operations, by default 600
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
    Additional resources:
    https://registry.opendata.aws/nsf-ncar-era5/

    Badges
    ------
    region:global dataclass:reanalysis dataset:era5 product:wind product:precip product:temp product:atmos provider:ncar
    """

    NCAR_ERA5_BUCKET_NAME = "nsf-ncar-era5"

    NCAR_EAR5_LAT = np.linspace(90, -90, 721)
    NCAR_EAR5_LON = np.linspace(0, 360, 1440, endpoint=False)

    def __init__(
        self,
        max_workers: int = 24,
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        async_workers: int | None = None,
        retries: int = 3,
    ):
        self._max_workers = max_workers
        self._cache = cache
        self._verbose = verbose
        self._async_workers = async_workers
        self._retries = retries
        self.async_timeout = async_timeout
        self._tmp_cache_hash: str | None = None
        self._calls = _CleanupAfterLastCall(self)

        self.store: ObjectStore | None = None

    async def _async_init(self) -> None:
        """Async initialization of the object store

        Note
        ----
        Unlike async fsspec filesystems, obstore stores are event-loop
        independent and could be built in ``__init__``; kept as a lazy async
        method to preserve the initialization seam.
        """
        # nsf-ncar-era5 lives in us-west-2; obstore does not follow S3 region
        # redirects, so the helper's us-east-1 default must be overridden
        self.store = obstore_store_from_url(
            f"s3://{self.NCAR_ERA5_BUCKET_NAME}",
            max_pool_connections=self._async_workers or 64,
            region="us-west-2",
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Function to get data

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the NCAR lexicon.

        Returns
        -------
        xr.DataArray
            ERA5 weather data array from NCAR ERA5
        """

        return _sync_async(self.fetch, time, variable, timeout=self.async_timeout)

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
            return. Must be in the NCAR_ERA5Lexicon.

        Returns
        -------
        xr.DataArray
            ERA5 weather data array from NCAR_ERA5
        """
        with self._calls:
            # Lazily initialize the object store on first use
            if self.store is None:
                await self._async_init()

            time, variable = prep_data_inputs(time, variable)
            # Create cache dir if doesnt exist
            Path(self.cache).mkdir(parents=True, exist_ok=True)

            # Make sure input time is valid
            self._validate_time(time)

            # Create tasks and group based on variable
            data_arrays: dict[str, list[xr.DataArray]] = {}
            async_tasks = []
            for task in self._create_tasks(time, variable).values():
                future = self.fetch_wrapper(task)
                async_tasks.append(future)

            # Now wait
            results = await gather_with_concurrency(
                async_tasks,
                max_workers=resolve_async_workers(
                    self._async_workers, len(async_tasks)
                ),
                desc="Fetching NCAR ERA5 data",
                verbose=self._verbose,
            )
            # Group based on variable
            for result in results:
                key = str(result.coords["variable"])
                if key not in data_arrays:
                    data_arrays[key] = []
                data_arrays[key].append(result)

            # Concat times for same variable groups
            array_list = []
            for arrs in data_arrays.values():
                if len(arrs) > 1 and "time" in arrs[0].dims:
                    # Only concat on time if multiple arrays and time dimension exists
                    array_list.append(xr.concat(arrs, dim="time"))
                else:
                    # For single arrays or arrays without time dim, just take the first
                    array_list.append(arrs[0])

            # Now concat varaibles
            res = xr.concat(array_list, dim="variable", coords="minimal")
            res.name = None  # remove name, which is kept from one of the arrays

            if "time" in res.dims:
                return with_grid_metadata(
                    res.sel(time=time, variable=variable), "latlon-0.25deg"
                )
            else:
                # For files without time dimension, just select variables
                logger.warning(
                    "No time dimension found in dataset, selecting variables only"
                )
                return with_grid_metadata(res.sel(variable=variable), "latlon-0.25deg")

    def cleanup(self) -> None:
        """Remove temporary files after the last active fetch completes."""
        if not self._cache:
            with suppress(FileNotFoundError):
                shutil.rmtree(self.cache)

    def _create_tasks(
        self, time: list[datetime], variable: list[str]
    ) -> dict[str, NCARAsyncTask]:
        """Create download tasks, each corresponding to one file on S3. The H5 file
        stored in the dataset contains

        Parameters
        ----------
        times : list[datetime]
            Timestamps to be downloaded (UTC).
        variables : list[str]
            List of variables to be downloaded.

        Returns
        -------
        list[dict]
            List of download tasks.
        """
        tasks: dict[str, NCARAsyncTask] = {}  # group pressure-level variables

        s3_pattern = "s3://nsf-ncar-era5/{product}/{year}{month:02}/{product}.{variable}.{grid}.{year}{month:02}{daystart:02}00_{year}{month:02}{dayend:02}23.nc"
        s3_pattern_accum = "s3://nsf-ncar-era5/{product}/{year1}{month1:02}/{product}.{variable}.{grid}.{year1}{month1:02}{daystart:02}06_{year2}{month2:02}{dayend:02}06.nc"
        for i, t in enumerate(time):
            for j, v in enumerate(variable):
                ncar_name, _ = NCAR_ERA5Lexicon[v]

                product = ncar_name.split("::")[0]
                variable_name = ncar_name.split("::")[1]
                grid = ncar_name.split("::")[2]
                level_index = int(ncar_name.split("::")[3])
                data_variable = f"{variable_name.split('_')[-1].upper()}"

                # Pressure is held in daily nc files
                if product == "e5.oper.an.pl":
                    daystart = t.day
                    dayend = t.day
                    time_index = t.hour
                    file_name = s3_pattern.format(
                        product=product,
                        variable=variable_name,
                        grid=grid,
                        year=t.year,
                        month=t.month,
                        daystart=daystart,
                        dayend=dayend,
                    )
                    meta = {}

                # Accumulated products are split into bi-monthly files which are have
                # the range (start, end], for example file:
                # e5.oper.fc.sfc.accumu.128_142_lsp.ll025sc.2025020106_2025021606.nc
                # will include lsp measurements for the times
                # 20250201T07:00:00, 20250201T08:00:00, ... , 20250216T06:00:00
                elif product == "e5.oper.fc.sfc.accumu":
                    # Data is stored in two time dims: forecast_initial_time, forecast_hour
                    # forecast_initial_time is at hours 06 and 18
                    # forecast_hour is between [1-12]
                    initial_time = t.replace(
                        hour=0, minute=0, second=0, microsecond=0
                    ) + pd.Timedelta(hours=((t.hour - 7) // 12) * 12 + 6)
                    fc_hour = int((t - initial_time).total_seconds() / 3600)
                    # Determine the start and end day for s3 file bi-monthly interval
                    if initial_time.day >= 16:
                        date1 = initial_time.replace(day=16)
                        if initial_time.month == 12:
                            date2 = initial_time.replace(
                                year=initial_time.year + 1, month=1, day=1
                            )
                        else:
                            date2 = initial_time.replace(
                                month=initial_time.month + 1, day=1
                            )
                    else:
                        date1 = initial_time.replace(day=1)
                        date2 = initial_time.replace(day=16)

                    file_name = s3_pattern_accum.format(
                        product=product,
                        variable=variable_name,
                        grid=grid,
                        year1=date1.year,
                        year2=date2.year,
                        month1=date1.month,
                        month2=date2.month,
                        daystart=date1.day,
                        dayend=date2.day,
                    )
                    time_index = i
                    meta = {
                        "forecast_initial_time": initial_time,
                        "forecast_hour": fc_hour,
                        "time": np.datetime64(t),
                    }

                # Surface held in monthly
                else:
                    daystart = 1
                    dayend = calendar.monthrange(t.year, t.month)[-1]
                    time_index = int(
                        (t - datetime(t.year, t.month, 1)).total_seconds() / 3600
                    )

                    file_name = s3_pattern.format(
                        product=product,
                        variable=variable_name,
                        grid=grid,
                        year=t.year,
                        month=t.month,
                        daystart=daystart,
                        dayend=dayend,
                    )
                    meta = {}

                # Place into dict, if we already have a request for a certain file
                # just append the time and variable needed
                if file_name in tasks:
                    tasks[file_name].ncar_time_indices[time_index] = np.datetime64(t)
                    tasks[file_name].ncar_level_indices[level_index] = v
                    tasks[file_name].ncar_meta[time_index] = meta
                else:
                    tasks[file_name] = NCARAsyncTask(
                        ncar_file_uri=file_name,
                        ncar_data_variable=data_variable,
                        ncar_time_indices={time_index: np.datetime64(t)},
                        ncar_level_indices={level_index: v},
                        ncar_meta={time_index: meta},
                    )

        return tasks

    async def fetch_wrapper(
        self,
        task: NCARAsyncTask,
    ) -> xr.DataArray:
        """Small wrapper to pack arrays into the DataArray"""
        out = await async_retry(
            self.fetch_array,
            task.ncar_file_uri,
            task.ncar_data_variable,
            list(task.ncar_time_indices.keys()),
            list(task.ncar_level_indices.keys()),
            task.ncar_meta,
            retries=self._retries,
            backoff=1.0,
            exceptions=(OSError, IOError, TimeoutError, ConnectionError),
        )
        # Rename levels coord to variable
        out = out.rename({"level": "variable", "longitude": "lon", "latitude": "lat"})
        out = out.assign_coords(variable=list(task.ncar_level_indices.values()))
        # Shouldnt be needed but just in case, to validate
        out = out.assign_coords(time=np.array(list(task.ncar_time_indices.values())))
        return out

    async def fetch_array(
        self,
        nc_file_uri: str,
        data_variable: str,
        time_idx: list[int],
        level_idx: list[int],
        ncar_meta: dict,
    ) -> xr.DataArray:
        """Fetches requested array from remote store

        Parameters
        ----------
        nc_file_uri : str
            S3 URI to NetCDF file
        data_variable : str
            Data variable name of the array to use in the NetCDF file
        time_idx : list[int]
            Time indexes (hours since start time of file)
        level_idx : list[int]
            Pressure level indices if applicable, should be same length as time_idx

        Returns
        -------
        xr.DataArray
            Data array loaded from requested file
        """
        logger.debug(
            f"Fetching NCAR ERA5 variable: {data_variable} in file {nc_file_uri}"
        )
        # Here we manually cache the data arrays, this is because fsspec caches the
        # extracted NetCDF file. Not super optimal, can have some repeat storage given
        # different level / time indexes
        # Not super optimal here... could have repeat data under different hashs but
        # better than saving the entire file on disk for like 1 date
        sha = hashlib.sha256(
            (
                str(nc_file_uri)
                + str(data_variable)
                + str(time_idx)
                + str(level_idx)
                + str(ncar_meta)
            ).encode()
        )
        filename = sha.hexdigest()
        cache_path = os.path.join(self.cache, filename)

        if os.path.exists(cache_path):
            ds = await asyncio.to_thread(
                xr.open_dataarray, cache_path, engine="h5netcdf", cache=False
            )
        else:
            if self.store is None:
                raise ValueError("Object store is not initialized")
            # Bucket-relative object key for the obstore store
            nc_key = nc_file_uri.removeprefix(f"s3://{self.NCAR_ERA5_BUCKET_NAME}/")
            # h5netcdf / h5py decode is blocking and GIL-bound; run in a thread
            # with a timeout. The read also performs the network byte-range
            # requests, hence the generous timeout compared to grib decodes
            ds = await cancellable_to_thread(
                _read_object_store_dataset,
                self.store,
                nc_key,
                data_variable,
                time_idx,
                level_idx,
                ncar_meta,
                timeout=300.0,
            )
            # Cache nc file if present
            if self._cache:
                await asyncio.to_thread(ds.to_netcdf, cache_path, engine="h5netcdf")

        return ds

    @classmethod
    def _validate_time(cls, times: list[datetime]) -> None:
        """Verify that date time is valid for ERA5 based on offline knowledge.

        Parameters
        ----------
        times : list[datetime]
            Timestamps to be downloaded (UTC).
        """
        for time in times:
            if time < datetime(1940, 1, 1):
                raise ValueError(
                    f"Requested date time {time} must be after January 1st, 1940 for NCAR ERA5"
                )
            if not (time - datetime(1900, 1, 1)).total_seconds() % 3600 == 0:
                raise ValueError(
                    f"Requested date time {time} needs to be 1 hour interval for NCAR ERA5"
                )

    @property
    def cache(self) -> str:
        """Return appropriate cache location."""
        cache_location = os.path.join(datasource_cache_root(), "ncar_era5")
        if not self._cache:
            if self._tmp_cache_hash is None:
                # First access for temp cache: create a random suffix to avoid collisions
                self._tmp_cache_hash = uuid.uuid4().hex[:8]
            cache_location = os.path.join(
                cache_location, f"tmp_ncar_{self._tmp_cache_hash}"
            )
        return cache_location


class _BlockLRU:
    """Least recently used cache of the fixed-size blocks of one object.

    Parameters
    ----------
    store : ObjectStore
        Object store to read from
    key : str
        Object key
    size : int
        Size of the object in bytes
    block_size : int
        Size of a block in bytes
    max_blocks : int
        Number of blocks kept
    """

    def __init__(
        self, store: ObjectStore, key: str, size: int, block_size: int, max_blocks: int
    ):
        self._store = store
        self._key = key
        self._size = size
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._blocks: OrderedDict[int, bytes] = OrderedDict()

    def __contains__(self, index: int) -> bool:
        return index in self._blocks

    def indices(self, offset: int, length: int) -> range:
        """Blocks that hold the byte range, which must not be empty."""
        end = min(offset + length, self._size)
        return range(offset // self.block_size, (end - 1) // self.block_size + 1)

    def fetch(self, index: int) -> bytes:
        """Download a block without caching it, safe to call from threads."""
        start = index * self.block_size
        end = min(start + self.block_size, self._size)
        return bytes(obs.get_range(self._store, self._key, start=start, end=end))

    def put(self, index: int, block: bytes) -> None:
        """Cache a block, dropping the least recently used one when full."""
        self._blocks[index] = block
        if len(self._blocks) > self.max_blocks:
            self._blocks.popitem(last=False)

    def get(self, index: int) -> bytes:
        """Return a block, downloading it if it is not cached."""
        block = self._blocks.get(index)
        if block is None:
            block = self.fetch(index)
            self.put(index, block)
        else:
            self._blocks.move_to_end(index)
        return block

    def read(self, offset: int, length: int) -> bytes:
        """Read a byte range that lies within the object from the blocks."""
        out = bytearray()
        while length > 0:
            index, start = divmod(offset, self.block_size)
            chunk = self.get(index)[start : start + length]
            out += chunk
            offset += len(chunk)
            length -= len(chunk)
        return bytes(out)

    def clear(self) -> None:
        """Drop all cached blocks."""
        self._blocks.clear()


class _ObstoreBlockCachedIO:
    """Block-cached file-like adapter over an obstore object for h5py.

    h5py issues many small scattered reads (metadata b-tree walks plus data
    chunks) against the multi-GB NetCDF objects; issuing one ranged GET per
    read makes the decode latency-bound. This shim serves reads from
    fixed-size blocks fetched via ``obs.get_range`` and kept in a small LRU,
    the same access pattern fsspec's block cache provided before the obstore
    migration. Returns plain ``bytes`` as h5py's file-object driver requires.

    Two block sizes are used. Data chunks span several large blocks (one hour
    of a pressure level file is about 50 MB), which are downloaded in parallel.
    The file metadata is scattered over the file in small pieces, a large
    block for each of these reads would download far more than is needed, so
    small reads are served from small blocks.

    Parameters
    ----------
    store : ObjectStore
        Object store to read from
    key : str
        Object key of the NetCDF file
    size : int
        Size of the object in bytes
    block_size : int, optional
        Size of the blocks holding data chunks, by default 8 MiB
    max_blocks : int, optional
        Number of data blocks kept, by default 16
    max_parallel : int, optional
        Number of data blocks downloaded at the same time, by default 8
    small_block_size : int, optional
        Size of the blocks holding file metadata and the largest read served
        from them, by default 256 KiB
    max_small_blocks : int, optional
        Number of metadata blocks kept, by default 64
    """

    def __init__(
        self,
        store: ObjectStore,
        key: str,
        size: int,
        block_size: int = 8 * 1024 * 1024,
        max_blocks: int = 16,
        max_parallel: int = 8,
        small_block_size: int = 256 * 1024,
        max_small_blocks: int = 64,
    ):
        self._size = size
        self._data = _BlockLRU(store, key, size, block_size, max_blocks)
        self._metadata = _BlockLRU(store, key, size, small_block_size, max_small_blocks)
        self._max_parallel = max_parallel
        self._pool: ThreadPoolExecutor | None = None
        self._pos = 0

    def _load_blocks(self, indices: Iterable[int], limit: int | None = None) -> None:
        """Download the data blocks that are not cached yet in parallel.

        Parameters
        ----------
        indices : Iterable[int]
            Data blocks needed
        limit : int | None, optional
            Largest number of blocks to download, by default None (as many as
            the cache holds). The remaining ones are downloaded when read.
        """
        limit = self._data.max_blocks if limit is None else limit
        missing = [i for i in dict.fromkeys(indices) if i not in self._data][:limit]
        if len(missing) < 2:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self._max_parallel)
        for index, block in zip(missing, self._pool.map(self._data.fetch, missing)):
            self._data.put(index, block)

    def prefetch(self, ranges: Iterable[tuple[int, int]]) -> None:
        """Download the data blocks of byte ranges ahead of the reads.

        h5py reads one chunk after the other and holds a process wide lock
        while it does, so the reads of all open files run one at a time. Blocks
        fetched here are downloaded in parallel and outside of that lock. A
        quarter of the cache is left to blocks read in between.

        Parameters
        ----------
        ranges : Iterable[tuple[int, int]]
            Byte ranges as (offset, length) pairs
        """
        indices = [
            index
            for offset, length in sorted(ranges)
            if length > 0
            for index in self._data.indices(offset, length)
        ]
        max_blocks = self._data.max_blocks
        self._load_blocks(indices, limit=max_blocks - max_blocks // 4)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._pos
        size = max(0, min(size, self._size - self._pos))
        if size == 0:
            return b""
        blocks = self._data.indices(self._pos, size)
        cached = blocks[0] in self._data and blocks[-1] in self._data
        if size <= self._metadata.block_size and not cached:
            out = self._metadata.read(self._pos, size)
        else:
            self._load_blocks(blocks)
            out = self._data.read(self._pos, size)
        self._pos += len(out)
        return out

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence {whence}")
        return self._pos

    def tell(self) -> int:
        return self._pos

    def close(self) -> None:
        self._data.clear()
        self._metadata.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


def _time_chunk_ranges(
    reader: _ObstoreBlockCachedIO,
    data_variable: str,
    time_idx: list[int],
    level_idx: list[int],
) -> dict[int, list[tuple[int, int]]]:
    """Locate the chunks of the requested time steps of an analysis file.

    Purely an optimization for the following read (see
    :py:meth:`_ObstoreBlockCachedIO.prefetch`): on any failure nothing is
    returned and the read downloads the data chunk by chunk.

    Parameters
    ----------
    reader : _ObstoreBlockCachedIO
        Block cached reader of the NetCDF file
    data_variable : str
        Data variable name of the array in the NetCDF file
    time_idx : list[int]
        Time indexes, the time is the first dimension of the array
    level_idx : list[int]
        Level indexes, the level is the second dimension of pressure level
        arrays (time, level, latitude, longitude). Ignored for other arrays.

    Returns
    -------
    dict[int, list[tuple[int, int]]]
        Byte ranges (offset, length) of the chunks of each time index that
        hold a requested level
    """
    try:
        with h5py.File(reader, "r") as file:
            if f"VAR_{data_variable}" in file:
                data_variable = f"VAR_{data_variable}"
            dataset = file[data_variable]
            chunks, shape = dataset.chunks, dataset.shape
            if chunks is None:
                return {}

            def chunk_start(index: int) -> int:
                """First time index of the chunk holding a time index"""
                return index // chunks[0] * chunks[0]

            # Chunk positions along the other dimensions, the same for every time
            others: list[Iterable[int]] = [
                range(0, n, c) for n, c in zip(shape[1:], chunks[1:])
            ]
            if len(shape) == 4:
                # Only the chunks that hold a requested pressure level
                others[0] = sorted({i // chunks[1] * chunks[1] for i in level_idx})
            ranges: dict[int, list[tuple[int, int]]] = {}
            for start in {chunk_start(i) for i in time_idx}:
                infos = (
                    dataset.id.get_chunk_info_by_coord(coord)
                    for coord in product([start], *others)
                )
                # Chunks that were never written have no position in the file
                ranges[start] = [
                    (info.byte_offset, info.size)
                    for info in infos
                    if info.byte_offset is not None
                ]
            return {i: ranges[chunk_start(i)] for i in time_idx}
    except Exception as e:
        logger.debug(f"NCAR ERA5 chunk prefetch skipped for {data_variable}: {e}")
        return {}


def _read_object_store_dataset(
    store: ObjectStore,
    nc_key: str,
    data_variable: str,
    time_idx: list[int],
    level_idx: list[int],
    ncar_meta: dict[int, dict[str, Any]],
) -> xr.DataArray:
    """Read and subset an S3-hosted NetCDF file synchronously via obstore.

    Only the byte ranges h5py requests are downloaded (block-cached ranged
    reads via :class:`_ObstoreBlockCachedIO`), never the whole multi-GB
    NetCDF object.
    Module-level so it can be dispatched to a worker thread (via
    ``cancellable_to_thread``) and patched in offline tests; the h5py decode
    is blocking and GIL-bound.

    Parameters
    ----------
    store : ObjectStore
        Object store rooted at the NCAR ERA5 bucket
    nc_key : str
        Bucket-relative key of the NetCDF file
    data_variable : str
        Data variable name of the array to use in the NetCDF file
    time_idx : list[int]
        Time indexes (hours since start time of file)
    level_idx : list[int]
        Pressure level indices if applicable
    ncar_meta : dict[int, dict[str, Any]]
        Per time index metadata, only used for accumulated products

    Returns
    -------
    xr.DataArray
        Data array loaded from requested file
    """
    try:
        size = int(obs.head(store, nc_key)["size"])
    except (FileNotFoundError, obs.exceptions.NotFoundError):
        raise FileNotFoundError(f"Object {nc_key} not found in store")
    reader = _ObstoreBlockCachedIO(store, nc_key, size)
    ranges = {}
    if "e5.oper.an." in nc_key:
        ranges = _time_chunk_ranges(reader, data_variable, time_idx, level_idx)
    with xr.open_dataset(reader, engine="h5netcdf", cache=False) as ds:
        # Sometimes data field have VAR_ prepended
        if f"VAR_{data_variable}" in ds:
            data_variable = f"VAR_{data_variable}"

        if data_variable not in ds:
            raise ValueError(
                f"Variable '{data_variable}' or 'VAR_{data_variable}' from task not found in dataset. "
                + f"Available variables: {list(ds.keys())}."
            )

        def load_steps(array: xr.DataArray) -> xr.DataArray:
            # One time step after the other: the chunks of a step are fetched
            # in parallel ahead of its read, which is the actual download
            parts = []
            for i in time_idx:
                reader.prefetch(ranges.get(i, []))
                parts.append(array.isel(time=[i]).load())
            return parts[0] if len(parts) == 1 else xr.concat(parts, dim="time")

        # Pressure level variable
        if "level" in ds.dims:
            da = load_steps(ds[data_variable].isel(level=list(level_idx)))
        # Other product indexing
        else:
            if "e5.oper.an.sfc" in nc_key:
                da = load_steps(ds[data_variable])
            elif "e5.oper.fc.sfc.accumu" in nc_key:
                # This is annoying here because we are dealing with mapping
                # two dimensions to a single time coord
                outputs = []
                ds_var = ds[data_variable]
                for i in time_idx:
                    out = ds_var.sel(forecast_hour=ncar_meta[i]["forecast_hour"])
                    out = out.sel(
                        forecast_initial_time=ncar_meta[i]["forecast_initial_time"]
                    )
                    out = out.expand_dims({"time": [ncar_meta[i]["time"]]}, axis=0)
                    out = out.drop_vars(
                        ["forecast_hour", "forecast_initial_time"],
                        errors="ignore",
                    )
                    outputs.append(out)
                da = xr.concat(outputs, dim="time", coords="minimal")
            else:
                raise ValueError("Unknown product")

            da = da.expand_dims({"level": [0]}, axis=1)
        # Load the data — this is the actual download
        da = da.load()
    return da
