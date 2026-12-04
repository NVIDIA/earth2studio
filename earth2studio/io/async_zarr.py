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
import concurrent
import concurrent.futures
import datetime
import itertools
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass

# import threading
from typing import TYPE_CHECKING, Any, TypeAlias

import fsspec
import fsspec.asyn
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from fsspec.asyn import AsyncFileSystem
from loguru import logger
from zarr import AsyncGroup
from zarr.core.array import CompressorsLike

from earth2studio.io.utils import (
    ArrayPlan,
    Indexer,
    _match_unit,
    plan_arrays,
    plan_write,
)
from earth2studio.utils.type import CoordSystem

if TYPE_CHECKING:
    import obstore.store

# One array write: its name, the stored positions of each dimension (None covers
# the whole axis) and the host memory payload to place there
_Write: TypeAlias = tuple[str, dict[Hashable, "np.ndarray | None"], np.ndarray]


def _positions(indexer: Indexer, size: int) -> np.ndarray:
    """Stored positions an indexer selects along an axis of the given size"""
    if isinstance(indexer, slice):
        return np.arange(*indexer.indices(size))
    return np.asarray(indexer)


def _spans_axis(indexer: Indexer, size: int) -> bool:
    """Whether an indexer covers a whole stored axis"""
    return isinstance(indexer, slice) and indexer.indices(size) == (0, size, 1)


@dataclass
class _ShardSpec:
    """Geometry of a sharded Zarr array, read back from the store metadata"""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    shards: tuple[int, ...]
    dtype: np.dtype
    fill_value: Any


class _ShardBuffer:
    """Host memory accumulation buffer for a single Zarr shard

    A shard is a single storage object holding many chunks, so a write that only
    covers part of a shard forces Zarr into a read-modify-write of the whole file.
    Concurrent partial writes to one shard therefore lose data. This buffer collects
    the chunks of a shard in host memory so that the shard can be emitted with a
    single write.

    The buffer is initialized to the array fill value, which makes a flush of an
    incomplete shard byte-for-byte identical to what an unwritten chunk would read
    back as. Partial shards are therefore safe to flush.

    Parameters
    ----------
    region : tuple[slice, ...]
        Region of the array covered by this shard, clipped to the array shape
    chunks : tuple[int, ...]
        Inner chunk shape of the array
    dtype : np.dtype
        Numpy data type of the array
    fill_value : Any
        Fill value of the array, used to initialize the buffer
    preexisting : bool
        If the shard object was already present in the store before this buffer was
        created. If so the buffer must be merged into the shard rather than
        overwriting it
    """

    __slots__ = (
        "data",
        "region",
        "chunks",
        "mask",
        "remaining",
        "claimed",
        "preexisting",
        "pending_copies",
        "pending_flush",
    )

    def __init__(
        self,
        region: tuple[slice, ...],
        chunks: tuple[int, ...],
        dtype: np.dtype,
        fill_value: Any,
        preexisting: bool,
    ) -> None:
        self.region = region
        self.chunks = chunks
        self.preexisting = preexisting
        self.claimed = False
        # Number of numpy copies into this buffer that are currently in flight
        # (started but mark() not yet called). async_flush must not begin setitem
        # while this is > 0, since the copy and the read race on buffer.data.
        self.pending_copies = 0
        # Set by async_flush when it claims the buffer while pending_copies > 0.
        # The last completing copy sees this and triggers the write.
        self.pending_flush = False

        extent = tuple(s.stop - s.start for s in region)
        if fill_value is None:
            self.data = np.zeros(extent, dtype=dtype)
        else:
            self.data = np.full(extent, fill_value, dtype=dtype)

        # Boolean mask over the inner chunk grid of this shard, makes repeated writes
        # of the same chunk idempotent
        grid = tuple(-(-e // c) for e, c in zip(extent, chunks))
        self.mask = np.zeros(grid, dtype=bool)
        self.remaining = int(np.prod(grid))

    def _grid_index(self, slices: tuple[slice, ...]) -> tuple[slice, ...]:
        """Converts a global slice tuple into inner chunk grid coordinates"""
        return tuple(
            slice((s.start - r.start) // c, -(-(s.stop - r.start) // c))
            for s, r, c in zip(slices, self.region, self.chunks)
        )

    def mark(self, slices: tuple[slice, ...]) -> None:
        """Marks the inner chunks covered by a global slice tuple as filled

        Parameters
        ----------
        slices : tuple[slice, ...]
            Global (array level) slices of the region that was just copied in
        """
        index = self._grid_index(slices)
        self.remaining -= int(np.count_nonzero(~self.mask[index]))
        self.mask[index] = True

    def filled_regions(self) -> list[tuple[tuple[slice, ...], np.ndarray]]:
        """Global slices and data views covering only the chunks that were filled

        Used on the merge path, where writing the untouched parts of the buffer would
        clobber data already present in the shard. Emits a single region when the
        filled chunks form a dense box (the common case), otherwise falls back to one
        region per chunk.

        Returns
        -------
        list[tuple[tuple[slice, ...], np.ndarray]]
            Global slices and the buffer views to write there
        """
        if self.remaining == 0:
            return [(self.region, self.data)]

        filled = np.argwhere(self.mask)
        if filled.size == 0:
            return []

        low = filled.min(axis=0)
        high = filled.max(axis=0) + 1
        box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
        if self.mask[box].all():
            cells = [tuple((int(a), int(b)) for a, b in zip(low, high))]
        else:
            cells = [tuple((int(i), int(i) + 1) for i in cell) for cell in filled]

        regions = []
        for cell in cells:
            local = tuple(
                slice(a * c, min(b * c, e))
                for (a, b), c, e in zip(cell, self.chunks, self.data.shape)
            )
            glob = tuple(
                slice(r.start + s.start, r.start + s.stop)
                for r, s in zip(self.region, local)
            )
            regions.append((glob, self.data[local]))
        return regions


class AsyncZarrBackend:
    """Async Zarr v3 IO Backend

    An asynchronous Zarr backend for inference pipelines that produce
    data faster than a store can absorb it synchronously. Iteratively generated dimensions
    (time, lead_time, ensemble) go into `parallel_coords` with their complete value sets,
    each inference step writes one slice along them, and `close()` is called at the end
    to drain pending writes and write out any incomplete shard. Remote stores are supported
    through `store`, and Zarr v3 sharding via `shard_coords` keeps the file count of
    large campaigns low.

    Warning
    -------
    Write restriction: a field may hold any subset of the store's labels
    along a dimension of `parallel_coords`, but every other dimension must be written
    in full. Those dimensions are a single chunk, so a partial write would make two
    writes share a chunk and race. A narrower write raises `ValueError`. The
    `variable` dimension is exempt: each label is a separate array, so any subset of
    variables may be written.

    Warning
    -------
    This IO backend presently does not support overwritting existing Zarr stores. Only
    creation of new arrays or writing to existing.

    Warning
    -------
    Enabling sharding via `shard_coords` buffers chunks in host memory until a shard is
    complete, trading host memory for a smaller file count. Budget roughly

        max_inflight_shards * 4 * prod(shard_shape) * itemsize + pool_size * write_bytes

    per process, since a flushing shard costs several times its own size once Zarr's
    encoded copy is counted. Sharded writes are also slower than unsharded ones, which
    is hidden as long as the model takes longer to produce a step than the store takes
    to absorb it. This latency hiding only applies in non-blocking mode; with
    ``blocking=True`` each shard flush runs synchronously.

    Warning
    -------
    When sharding, a shard must not contain data owned by more than one process. This
    backend keeps every shard object to a single write by buffering its chunks, but that
    only holds within a process, separate ranks have separate buffers. If two ranks each
    hold part of the same shard they will both write it in full and the later write
    wins, silently discarding the other's data. Shard along a coordinate that each rank
    owns entirely (typically `lead_time`, since a rank runs a whole forecast), not along
    the coordinate the work is distributed over.

    Parameters
    ----------
    file_name : str | None
        Path location to place zarr store. Required unless `store` is provided,
        in which case it is ignored (the store then defines the output location)
        and may be None.
    parallel_coords : CoordSystem
        Coordinates that enable parallel writes during inference. These coordinates
        specify which dimensions will be written in parallel via async operations,
        typically representing dimensions that are iteratively generated (such as time
        or lead_time). The chunk size for each of these dimensions will be set to 1.
        These coordinates should contain the complete set of values needed for the
        entire  inference pipeline. The remaining coordinates of a given array will be
        populated upon the first write to the respective array.
    fs_factory : Callable[..., fsspec.spec.AbstractFileSystem] | None, optional
        Deprecated, use `store` instead. FSSpec file system factory method: a
        callable that returns an instance of the filesystem to write with.
        When ``None`` (default) the fsspec machinery is skipped entirely — output
        goes to the `store` if provided, otherwise straight to a local zarr
        store at `file_name`. Ignored (and not validated) when `store` is
        provided, by default None
    blocking : bool, optional
        Blocking write calls in the synchronous API. When set to false, the IO backend
        will execute write calls in separate threads. Users should call the `close()`
        API to ensure all threads have finished / cleaned up, by default True
    pool_size : int, optional
        The thread / async loop pool used with the synchronous write API in non-blocking
        mode, by default 8
    async_timeout : int, optional
        Async operation timeout for a given write operation, by default 600. When
        sharding, the write that completes a shard carries the entire flush plus any
        wait for a concurrency slot, so this should be scaled with shard size and
        expected store throughput.
    zarr_kwargs : dict[str, Any], optional
        Additional keyword arguments to provide to the
        :func:`zarr.api.asynchronous.open` function, by default {"mode": "a"}
    zarr_codecs: CompressorsLike, optional
        Compression codec to use when creating any new arrays. If None, will use no
        compressor, by default None
    chunked_coords : dict[str, int], optional
        Chunk sizes for coordinates that are not in `parallel_coords`. By default any
        such coordinate is stored as a single chunk spanning its full length. Keys not
        present in a given array are ignored. A coordinate in `parallel_coords` is
        always chunked with a size of 1 and raises a ValueError here unless the
        requested size is 1; use `shard_coords` to group such coordinates into larger
        shards, by default {}
    shard_coords : dict[str, int], optional
        Number of elements per shard along the given coordinates, enabling Zarr v3
        sharding. Each value must be a multiple of that coordinate's chunk size, and any
        coordinate not listed uses a shard size equal to its chunk size. See the
        Sharding notes below. By default, {} (unsharded).
    max_inflight_shards : int, optional
        Maximum number of shard flushes allowed to run at once. Concurrent flushes are
        what keep sharded write throughput up, at the cost of holding that many shards
        in memory. Lower it if memory is tight, raise it if writes are the bottleneck
        and the store has bandwidth to spare, by default 4
    store : str | zarr.abc.store.Store | obstore store, optional
        Output store, bypassing fsspec entirely so cloud writes use obstore's
        native put / multipart upload. Accepts a plain local path
        (``out/forecast.zarr``), a store URL resolved with
        ``obstore.store.from_url`` (e.g. ``s3://bucket/forecast.zarr``,
        ``gs://bucket/out.zarr``, ``file:///tmp/out.zarr``), an obstore store
        instance, or an already constructed zarr store. Credentials are resolved
        from the environment by obstore unless passed via `store_kwargs`. When set,
        `file_name` and `fs_factory` are ignored, by default None
    store_kwargs : dict[str, Any], optional
        Additional configuration forwarded to ``obstore.store.from_url`` when
        `store` is a URL string (e.g. ``region``, ``skip_signature``, credentials),
        by default {}

    Raises
    ------
    ImportError
        If Zarr 2.0 is installed. This io backend only supports Zarr 3.0
    TypeError
        If a provided fs_factory is not a callable when no `store` is given
    ValueError
        If a `shard_coords` value is not positive, if neither `file_name` nor
        `store` is provided, or if `store_kwargs` is passed with a non-URL store

    Warns
    -----
    FutureWarning
        If `fs_factory` is provided; pass the output location via `store`

    Notes
    -----
    Relation to ZarrBackend

    Exposes the same surface as :class:`ZarrBackend` and can be used as a drop-in
    replacement, with a few behavioral differences:

    - `add_array` accepts an :class:`xarray.DataArray` template instead of a
      coordinate system and tensor, and creates data arrays for each variable
      label (or a single array named by the template). It is idempotent, so it
      is safe to call from every rank of a distributed job.
    - In non-blocking mode a failed write raises at a later `write`, `flush` or
      `close` rather than at the failing call, and inputs are copied so callers
      may freely reuse their buffers.
    - `coords` is read back from the store, and `__getitem__` flushes pending
      writes first; intended for inspection, not reads in a write loop.
    - Consolidated metadata is not maintained; consolidate at the end of a
      pipeline if desired, e.g. ``zarr.consolidate_metadata(io.store)``.

    Sharding

    Because every coordinate in `parallel_coords` is chunked with a size of 1, a large
    inference campaign can produce an enormous number of small files, which is a common
    way to exhaust an inode quota on a parallel filesystem. Sharding packs many chunks
    into a single storage object to avoid that. The chunk layout is unchanged, so
    readers still fetch one chunk at a time and only the file count changes.

    A shard is one object, so writing part of one would force Zarr to read, modify and
    rewrite all of it. To keep every shard to a single write, this backend accumulates
    a shard's chunks in host memory and writes it once complete, hence the memory and
    throughput tradeoffs in the warnings above.

    Shard sizes need not divide evenly into a coordinate. `close()` writes out any shard
    that never filled, using the array fill value where nothing was supplied, which
    reads back exactly as an unwritten chunk would. Writing into a shard already present
    in the store still works but falls back to a read-modify-write of the whole shard
    and logs a warning. That happens when `close()` or `flush()` is called mid run and
    the same shards are written again, or when restarting into a store left with
    incomplete shards, so aligning restart boundaries with the shard size keeps writes
    on the fast path.

    Sharding composes with `zarr_codecs`, which compresses the inner chunks within a
    shard, and with `chunked_coords`, which sets the chunk size of coordinates outside
    `parallel_coords`.

    Examples
    --------
    Write a forecast one lead time at a time, hiding the IO behind the model steps:

    >>> import numpy as np
    >>> import xarray as xr
    >>> from earth2studio.utils.coords import coord_array
    >>> times = np.array([np.datetime64("2024-01-01")])
    >>> lead_times = np.array([np.timedelta64(6 * i, "h") for i in range(4)])
    >>> io = AsyncZarrBackend(
    ...     "forecast.zarr",
    ...     parallel_coords={"time": times, "lead_time": lead_times},
    ...     blocking=False,
    ...     shard_coords={"lead_time": 4},  # optional: 4 chunks per storage object
    ... )
    >>> template = coord_array(
    ...     ("time", "lead_time", "variable", "lat", "lon"),
    ...     {
    ...         "time": times,
    ...         "lead_time": lead_times,
    ...         "variable": ["t2m", "z500"],
    ...         "lat": np.linspace(-90, 90, 721),
    ...         "lon": np.linspace(0, 360, 1440, endpoint=False),
    ...     },
    ... )
    >>> io.add_array(template)
    >>> for i in range(len(lead_times)):
    ...     x = xr.DataArray(  # model output for this lead time
    ...         np.random.randn(1, 1, 721, 1440).astype("float32"),
    ...         dims=("time", "lead_time", "lat", "lon"),
    ...         coords={
    ...             "time": times,
    ...             "lead_time": lead_times[i : i + 1],
    ...         },
    ...     )
    ...     io.write(x.expand_dims("variable").assign_coords(variable=["t2m"]))
    >>> io.close()  # drain pending writes, write out any incomplete shard
    """

    def __init__(
        self,
        file_name: str | None,
        parallel_coords: CoordSystem,
        fs_factory: Callable[..., fsspec.spec.AbstractFileSystem] | None = None,
        blocking: bool = True,
        pool_size: int = 8,
        async_timeout: int = 600,
        zarr_kwargs: dict[str, Any] = {"mode": "a"},
        zarr_codecs: CompressorsLike = None,
        chunked_coords: dict[str, int] = {},
        shard_coords: dict[str, int] = {},
        max_inflight_shards: int = 4,
        store: "str | zarr.abc.store.Store | obstore.store.ObjectStore | None" = None,
        store_kwargs: dict[str, Any] = {},
    ) -> None:
        # Obstore-backed output store; when set the fsspec machinery is bypassed
        # and every loop in the pool shares this single store instance (obstore
        # binds each request to the calling event loop, so cross-loop sharing is
        # safe and mirrors the shared state of the remote object store)
        self._object_store = self._resolve_store(store, store_kwargs)

        # FutureWarning rather than DeprecationWarning so end users actually
        # see it: Python hides DeprecationWarning outside __main__ code
        if fs_factory is not None:
            warnings.warn(
                "fs_factory is deprecated and will be removed in a future "
                "release; pass the output location via `store` instead (a "
                "path, s3:// / gs:// URL, obstore store, or zarr store)",
                FutureWarning,
                stacklevel=2,
            )
        if file_name is not None and self._object_store is not None:
            logger.warning(
                "Both file_name and store were provided; file_name is ignored "
                "and the store defines the output location"
            )

        # `store` takes precedence; the legacy fsspec path only runs when no
        # store is given AND a deprecated fs_factory was supplied. The default
        # (neither) writes straight to a zarr LocalStore, fsspec-free.
        if self._object_store is None:
            if file_name is None:
                raise ValueError(
                    "An output location is required: pass `store` (preferred) "
                    "or `file_name`"
                )
            if fs_factory is None:
                self._object_store = zarr.storage.LocalStore(root=file_name)
            elif not callable(fs_factory):
                raise TypeError(
                    "fs_factory must be a callable that returns a fsspec.spec.AbstractFileSystem"
                )
            else:
                # Legacy fsspec path only: uncached filesystems are needed so
                # each loop in the pool gets its own instance
                # (multi-threading); silent since the details would only
                # confuse users of the deprecated path
                AsyncFileSystem.cachable = False

        self.overwrite = False  # Not formally supported
        self.parallel_coords = self._scrub_coordinates(parallel_coords.copy())
        # Parameter to also chunk some of the other dims if needed
        self.chunked_coords: dict[str, int] = dict(chunked_coords)
        self.shard_coords: dict[str, int] = dict(shard_coords)
        self.zarr_codecs = zarr_codecs

        for key, value in self.shard_coords.items():
            if value <= 0:
                raise ValueError(
                    f"Shard size for coordinate '{key}' must be positive but got {value}"
                )

        # A parallel dimension must stay at a chunk size of 1: writes along it come
        # from independent processes, so a chunk spanning several labels would be
        # written concurrently by more than one of them
        for key, value in self.chunked_coords.items():
            if value <= 0:
                raise ValueError(
                    f"Chunk size for coordinate '{key}' must be positive but got {value}"
                )
            if key in self.parallel_coords and value != 1:
                raise ValueError(
                    f"Chunk size {value} requested for coordinate '{key}', which is in "
                    "`parallel_coords`. Parallel coordinates are always chunked with a "
                    "size of 1 so concurrent writers never share a chunk; use "
                    "`shard_coords` to group them into larger shards instead."
                )

        self._closed = False
        # Cached store layout used by the new DataArray protocol. _coords holds every
        # stored coordinate variable (dimension coords and auxiliaries) as an
        # xr.Variable; _arrays holds the stored data arrays and their dimension sizes
        # in order; _coord_values holds the 1-D dimension-coordinate labels used to map
        # a field's labels to stored positions. All caches are updated only when arrays
        # are created by add_array, and read back from the store at construction so
        # reopened stores work as expected.
        self._coords: dict[Hashable, xr.Variable] = {}
        self._arrays: dict[str, dict[Hashable, int]] = {}
        self._coord_values: dict[Hashable, np.ndarray] = {}

        # Shard accumulation state, shared across every loop in the pool so all access
        # is guarded by a threading lock (the loops live in different threads, an
        # asyncio lock would provide no mutual exclusion between them)
        self._shard_lock = threading.Lock()
        self._shard_specs: dict[str, _ShardSpec | None] = {}
        self._shard_buffers: dict[tuple[str, tuple[int, ...]], _ShardBuffer] = {}
        self._flushed_shards: set[tuple[str, tuple[int, ...]]] = set()
        self._shard_flush_futures: dict[
            tuple[str, tuple[int, ...]], concurrent.futures.Future
        ] = {}
        self._inflight_flushes: list[concurrent.futures.Future] = []
        self._merge_warned: set[str] = set()
        self._live_warned = False

        if max_inflight_shards < 1:
            raise ValueError(
                f"max_inflight_shards must be at least 1 but got {max_inflight_shards}"
            )
        self.max_inflight_shards = max_inflight_shards

        # Async / multi-thread items
        self.blocking = blocking
        if blocking:
            pool_size = 1
        self.async_timeout = async_timeout
        self.io_futures: list[concurrent.futures._base.Future] = []
        self.pool_index = 0
        self.loop_pool = self._initialize_loop_pool(pool_size)
        self.fs_pool = []
        self.zarr_pool = []
        logger.debug(f"Setting up Zarr object pool of size {pool_size}, may take a bit")
        for loop in self.loop_pool:
            future = asyncio.run_coroutine_threadsafe(
                self._initialize_zarr_group(file_name, fs_factory, zarr_kwargs), loop
            )
            zs0, fs0 = future.result()
            self.zarr_pool.append(zs0)
            self.fs_pool.append(fs0)

        # Set up base zarr group file system on current thread loop
        # (good for blocking calls and direct async)
        loop = fsspec.asyn.get_loop()
        self.root, self.fs = fsspec.asyn.sync(
            loop, self._initialize_zarr_group, file_name, fs_factory, zarr_kwargs
        )
        fsspec.asyn.sync(loop, self._validate_parallel_coords)
        self.loop = loop
        fsspec.asyn.sync(loop, self._read_layout)

    @staticmethod
    def _resolve_store(
        store: "str | zarr.abc.store.Store | obstore.store.ObjectStore | None",
        store_kwargs: dict[str, Any],
    ) -> zarr.abc.store.Store | None:
        """Resolves the `store` parameter into a zarr store, or None.

        Parameters
        ----------
        store : str | zarr.abc.store.Store | obstore.store.ObjectStore | None
            Plain local path, store URL (resolved with
            ``obstore.store.from_url``), obstore store instance, already
            constructed zarr store, or None for the fsspec path
        store_kwargs : dict[str, Any]
            Configuration forwarded to ``obstore.store.from_url`` for URL inputs

        Returns
        -------
        zarr.abc.store.Store | None
            Writable zarr store, or None when no store was requested
        """
        if store is None:
            return None
        if store_kwargs and not isinstance(store, str):
            raise ValueError(
                "store_kwargs only applies when store is a URL string; "
                "configure the provided store instance directly instead"
            )
        if isinstance(store, zarr.abc.store.Store):
            if store.read_only:
                raise ValueError(
                    "Provided zarr store is read-only; the IO backend needs a "
                    "writable store"
                )
            if isinstance(store, zarr.storage.FsspecStore):
                raise ValueError(
                    "FsspecStore binds its filesystem to a single event loop and "
                    "cannot be shared across this backend's loop pool; use the "
                    "(deprecated) fs_factory parameter for fsspec-backed writes "
                    "instead"
                )
            return store

        if isinstance(store, str):
            # A schemeless string is a local path, so `store` covers the
            # local case without a URL ceremony
            if "://" not in store:
                if store_kwargs:
                    raise ValueError(
                        "store_kwargs only applies to remote store URLs; "
                        "local paths take no configuration"
                    )
                return zarr.storage.LocalStore(root=store)

            import obstore.store

            store = obstore.store.from_url(store, **store_kwargs)
        return zarr.storage.ObjectStore(store, read_only=False)

    def _initialize_loop_pool(
        self, max_pool_size: int
    ) -> list[asyncio.AbstractEventLoop]:
        """Initializes asyncio loop (thread) pool

        Parameters
        ----------
        max_pool_size : int
            Pool size

        Returns
        -------
        list[asyncio.AbstractEventLoop]
            List of asyncio event loops in seperate threads
        """
        loops = []
        for _ in range(max_pool_size):
            loops.append(asyncio.new_event_loop())
            threading.Thread(target=loops[-1].run_forever, daemon=True).start()
        return loops

    async def _validate_parallel_coords(self) -> None:
        """Runs a few checks on the parallel coords to make sure they are valid"""
        # Verify all index coordinate arrays have unique values
        for key, value in self.parallel_coords.items():
            if len(np.unique(value)) != len(value):
                raise ValueError(
                    f"Chunked coordinate array '{key}' contains duplicate values. "
                    + "All index coordinates must have unique values."
                )
            if await self.root.contains(key):
                # Check that all elements in value are in parallel_coords array
                data = await (await self.root.get(key)).getitem(slice(None))
                if not np.array_equal(data, value):
                    raise ValueError(
                        f"Parallel coordinate array '{key}' already present in Zarr store but has different values than provided array. "
                        + "This isn't allowed, either make them the same, create a new Zarr store (suggested) or modify the existing arrays manually."
                    )

    async def _initialize_zarr_group(
        self,
        root: str | None,
        fs_factory: Callable[..., fsspec.spec.AbstractFileSystem] | None,
        zarr_kwargs: dict[str, Any] = {},
    ) -> tuple[AsyncGroup, fsspec.AbstractFileSystem | None]:
        """Initializes both the fsspec filesystem and zarr group, its critical this
        function is called inside the correct loop

        Parameters
        ----------
        root : str | None
            Root location of the zarr store; unused on the object-store path
        fs_factory : Callable[..., fsspec.spec.AbstractFileSystem] | None
            fsspec factory method; unused on the object-store path
        zarr_kwargs : dict[str, Any], optional
            Zarr open key word arguments, by default {}

        Returns
        -------
        tuple[zarr.AsyncGroup, fsspec.AbstractFileSystem | None]
            Initialzied zarr group and file system (None when an obstore-backed
            store is used, which needs no fsspec session handling)
        """
        if self._object_store is not None:
            # One shared store yields identical groups, so reuse the first and
            # skip a redundant metadata round trip per pool loop (obstore binds
            # each request to the calling loop, so cross-loop reuse is safe)
            if len(self.zarr_pool) > 0:
                return self.zarr_pool[0], None
            fs = None
            zstore: zarr.abc.store.Store = self._object_store
        else:
            if fs_factory is None or root is None:
                raise ValueError(
                    "fs_factory and file_name are required when no store is provided"
                )
            fs = fs_factory()
            if "local" in fs.protocol:
                zstore = zarr.storage.LocalStore(root=root)
            elif "memory" in fs.protocol:
                # In in memory store we just reuse the same zarr object for the entire pool
                # async loop is not a concern here
                if len(self.zarr_pool) > 0:
                    return self.zarr_pool[0], fs
                zstore = zarr.storage.MemoryStore()
            else:
                if not fs.asynchronous:
                    raise TypeError(
                        f"Initialized file system {fs} needs to be asynchronous"
                    )
                zstore = zarr.storage.FsspecStore(fs, path=root)

        # Zarr ≥3.1 reads a zarr.json consolidated-metadata snapshot
        # Any workflow calling zarr.consolidate_metadata on exit therefore makes arrays
        # created on the next run invisible to the backend's own lookups.
        if zarr_kwargs.get("use_consolidated"):
            logger.warning(
                "Ignoring use_consolidated, this backend requires live store"
                "membership to create and write arrays"
            )
        zarr_kwargs = {**zarr_kwargs, "use_consolidated": False}
        zs = await zarr.api.asynchronous.open(store=zstore, **zarr_kwargs)
        return zs, fs

    async def _read_layout(self) -> None:
        """Reads the arrays and coordinates already in the store into the caches

        A reopened store then validates templates and writes exactly like one this
        process created, which is what makes restarts and resumed runs work.
        """
        arrays = {name: array async for name, array in self.root.arrays()}
        dims_of: dict[str, tuple[Hashable, ...]] = {
            name: tuple(array.metadata.dimension_names or (name,))
            for name, array in arrays.items()
        }
        # A coordinate array is either a dimension coordinate (its only dimension is
        # itself) or an auxiliary coordinate listed by a data array, CF style
        coord_names = {name for name, dims in dims_of.items() if dims == (name,)}
        for array in arrays.values():
            listed = array.metadata.attributes.get("coordinates", "")
            coord_names.update(str(listed).split())

        for name, array in arrays.items():
            if name in coord_names:
                values = await array.getitem(slice(None))
                self._cache_coord(
                    name,
                    xr.Variable(dims_of[name], values, dict(array.metadata.attributes)),
                )
            else:
                self._arrays[name] = dict(zip(dims_of[name], array.shape))
        # Writes into a reopened store must stage whole shards, as after add_array
        await self._register_shard_specs(list(self._arrays))

    def _cache_coord(self, name: Hashable, variable: xr.Variable) -> None:
        """Records a stored coordinate, and its labels when it is a dimension coord"""
        self._coords[name] = variable
        if variable.dims == (name,):
            self._coord_values[name] = np.asarray(variable.values)

    async def _create_arrays(self, plan: ArrayPlan, auxiliary: tuple[str, ...]) -> None:
        """Creates the coordinate and data arrays an array plan describes

        Parameters
        ----------
        plan : ArrayPlan
            Storage the template requires, from :func:`earth2studio.io.utils.plan_arrays`
        auxiliary : tuple[str, ...]
            Names of the auxiliary coordinates of the data arrays, listed in their CF
            ``coordinates`` attribute so Xarray opens them as coordinates
        """
        for key, variable in plan.coords.items():
            name = str(key)
            if await self.root.contains(name) and not self.overwrite:
                continue
            values = np.asarray(variable.values)
            logger.debug(f"Writing coordinate array {name} to zarr store")
            array = await self.root.create_array(
                name=name,
                shape=values.shape,
                chunks=values.shape,
                dtype=values.dtype,
                dimension_names=[str(dim) for dim in variable.dims],
                attributes={str(key): value for key, value in variable.attrs.items()},
                overwrite=self.overwrite,
                compressors=self.zarr_codecs,
            )
            await array.setitem(Ellipsis, values)

        attributes: dict[str, Any] = {
            str(key): value for key, value in plan.attrs.items()
        }
        if auxiliary:
            attributes["coordinates"] = " ".join(auxiliary)

        sizes = dict(zip(plan.dims, plan.shape))
        chunked = self._compute_chunks(sizes)
        for name in plan.names:
            if await self.root.contains(name) and not self.overwrite:
                continue
            chunks = tuple(chunked.values())
            shards = self._compute_shards(name, sizes, chunked, plan.dtype)
            logger.debug(
                f"Initializing array {name} with shape {plan.shape} with chunks "
                + f"{chunks} shards {shards} dtype {plan.dtype}"
            )
            await self.root.create_array(
                name=name,
                shape=plan.shape,
                chunks=chunks,
                shards=shards,
                dtype=plan.dtype,
                fill_value=plan.fill_value,
                dimension_names=[str(dim) for dim in plan.dims],
                attributes=attributes,
                overwrite=self.overwrite,
                compressors=self.zarr_codecs,
            )

        self.overwrite = False
        await self._register_shard_specs(list(plan.names))

    def _compute_chunks(self, sizes: Mapping[Hashable, int]) -> dict[Hashable, int]:
        """Chunk size of each dimension of an array

        Dimensions of `parallel_coords` are always chunked with a size of one so writes
        along them never share a chunk, and `chunked_coords` cannot override that;
        every other dimension is a single chunk unless `chunked_coords` says otherwise.

        Parameters
        ----------
        sizes : Mapping[Hashable, int]
            Size of each dimension of the array, in dimension order

        Returns
        -------
        dict[Hashable, int]
            Chunk size of each dimension, in dimension order
        """
        chunked = {
            dim: 1 if dim in self.parallel_coords else size
            for dim, size in sizes.items()
        }
        chunked.update(
            {
                dim: size
                for dim, size in self.chunked_coords.items()
                if dim in chunked and dim not in self.parallel_coords
            }
        )
        return chunked

    def _compute_shards(
        self,
        name: str,
        array_coords: Mapping[Hashable, int],
        chunked: Mapping[Hashable, int],
        dtype: np.dtype,
    ) -> tuple[int, ...] | None:
        """Resolves the shard shape of an array from the user provided `shard_coords`

        Parameters
        ----------
        name : str
            Array name, used for error messages
        array_coords : Mapping[Hashable, int]
            Size of each dimension of the array, in dimension order
        chunked : Mapping[Hashable, int]
            Chunk size of each dimension of the array
        dtype : np.dtype
            Numpy data type of the array, used for the memory estimate

        Returns
        -------
        tuple[int, ...] | None
            Shard shape, or None if this array should not be sharded

        Raises
        ------
        ValueError
            If a shard size is not a multiple of the corresponding chunk size
        """
        if not self.shard_coords:
            return None

        unmatched = set(self.shard_coords) - set(array_coords)
        if unmatched:
            logger.warning(
                f"shard_coords keys {sorted(unmatched)} do not appear in array '{name}' "
                + "and will be ignored. The array will be unsharded along those coordinates."
            )

        shards: dict[Hashable, int] = {}
        for key, size in array_coords.items():
            chunk_size = chunked[key]
            if key not in self.shard_coords:
                shards[key] = chunk_size if key in self.parallel_coords else size
                continue

            shard_size = self.shard_coords[key]
            if shard_size % chunk_size != 0:
                raise ValueError(
                    f"Shard size {shard_size} for coordinate '{key}' of array '{name}' "
                    + f"must be a multiple of its chunk size {chunk_size}. "
                    + "Coordinates in `parallel_coords` have a chunk size of 1, others "
                    + "default to their full length unless set via `chunked_coords`."
                )
            dim_size = size
            if key not in self.parallel_coords and shard_size < dim_size:
                raise ValueError(
                    f"Shard size {shard_size} for coordinate '{key}' of array '{name}' "
                    + f"is smaller than its length {dim_size}. Non-parallel coordinates "
                    + "are always written as a single slice so their shard size must "
                    + "cover the full dimension. Set the shard size to at least "
                    + f"{dim_size} or add '{key}' to `parallel_coords`."
                )
            if shard_size > dim_size:
                logger.warning(
                    f"Shard size {shard_size} for coordinate '{key}' of array '{name}' "
                    + f"exceeds its length {dim_size}, the shard will be truncated"
                )
            shards[key] = shard_size

        shard_shape = tuple(shards.values())
        # No dimension is actually grouped, skip the sharding codec entirely
        if shard_shape == tuple(chunked.values()):
            logger.debug(
                f"Shard shape of array {name} matches its chunk shape, not sharding"
            )
            return None

        buffer_bytes = int(np.prod(shard_shape)) * np.dtype(dtype).itemsize
        logger.info(
            f"Array {name} sharded with shape {shard_shape}, each in flight shard "
            + f"buffer holds {buffer_bytes / 1e9:.2f} GB of host memory"
        )
        return shard_shape

    def _scrub_coordinates(self, coords: CoordSystem) -> CoordSystem:
        """And cleaning / adjustment operations on coordinates, modifies in place

        Parameters
        ----------
        coords : CoordSystem
            Input coordinate system

        Returns
        -------
        CoordSystem
            Scrubbed coordinate system
        """
        for key, value in coords.items():
            # Handle some datetime conversions for users. Python datetimes hold
            # microseconds exactly; nanoseconds would wrap years outside 1678-2262
            if np.issubdtype(value.dtype, object):
                if isinstance(value[0], datetime.datetime):
                    coords[key] = value.astype("datetime64[us]")
                elif isinstance(value[0], datetime.timedelta):
                    coords[key] = value.astype("timedelta64[us]")

            if len(coords[key].shape) == 0:
                raise ValueError(
                    f"Coordinate {key} has a 0 shape, needs to be a 1D coordinate"
                )

        return coords

    async def _register_shard_specs(self, array_names: list[str]) -> None:
        """Records the shard geometry of each array, read back from the Zarr metadata

        Reading the geometry back from the store (rather than recomputing it) keeps
        this correct when writing into an array that already exists, which may have
        been created with a different shard configuration.

        Parameters
        ----------
        array_names : list[str]
            Array names to register
        """
        for name in array_names:
            if name in self._shard_specs:
                continue
            zarray = await self.root.get(name)
            if zarray.shards is None:
                self._shard_specs[name] = None
                continue
            self._shard_specs[name] = _ShardSpec(
                shape=tuple(zarray.shape),
                chunks=tuple(zarray.chunks),
                shards=tuple(zarray.shards),
                dtype=zarray.dtype,
                fill_value=zarray.metadata.fill_value,
            )

    async def _shard_exists(
        self, name: str, zarray: Any, shard_index: tuple[int, ...]
    ) -> bool:
        """Checks if a shard object is already present in the store

        A shard that is already present cannot be overwritten wholesale, doing so would
        discard the chunks it already holds. This is what makes restarting into an
        existing store safe, the in memory bookkeeping alone cannot know what a previous
        process wrote.

        Parameters
        ----------
        name : str
            Array name
        zarray : zarr.AsyncArray
            Array to probe, must belong to the calling loop's Zarr group
        shard_index : tuple[int, ...]
            Index of the shard in the shard grid

        Returns
        -------
        bool
            True if the shard is present, or if the check could not be performed
        """
        with self._shard_lock:
            if (name, shard_index) in self._flushed_shards:
                return True
        try:
            chunk_key = zarray.metadata.chunk_key_encoding.encode_chunk_key(shard_index)
            store_path = zarray.store_path
            key = f"{store_path.path}/{chunk_key}" if store_path.path else chunk_key
            return await store_path.store.exists(key)
        except Exception as e:
            # Assume the shard exists, the merge path is slower but never destructive
            logger.debug(
                f"Could not probe shard {shard_index} of array {name} ({e}), "
                + "assuming it exists"
            )
            return True

    async def _stage_chunk(
        self,
        name: str,
        zarray: Any,
        spec: _ShardSpec,
        array_slice: tuple[slice, ...],
        data: np.ndarray,
    ) -> None:
        """Accumulates a single chunk into its shard buffer, flushing once complete

        Parameters
        ----------
        name : str
            Array name
        zarray : zarr.AsyncArray
            Array to write into, must belong to the calling loop's Zarr group
        spec : _ShardSpec
            Shard geometry of the array
        array_slice : tuple[slice, ...]
            Global slices of the array this chunk occupies
        data : np.ndarray
            Chunk data
        """
        # Concretize any full dimension slices so the shard math has real bounds
        array_slice = tuple(
            slice(0, size) if s.start is None else s
            for s, size in zip(array_slice, spec.shape)
        )
        shard_index = tuple(s.start // h for s, h in zip(array_slice, spec.shards))
        key = (name, shard_index)

        with self._shard_lock:
            buffer = self._shard_buffers.get(key)
            if buffer is not None:
                buffer.pending_copies += 1

        if buffer is None:
            # Probe outside the lock, a concurrent duplicate probe is harmless
            preexisting = await self._shard_exists(name, zarray, shard_index)
            region = tuple(
                slice(i * h, min((i + 1) * h, size))
                for i, h, size in zip(shard_index, spec.shards, spec.shape)
            )
            candidate = _ShardBuffer(
                region, spec.chunks, spec.dtype, spec.fill_value, preexisting
            )
            with self._shard_lock:
                buffer = self._shard_buffers.setdefault(key, candidate)
                buffer.pending_copies += 1
                live = len(self._shard_buffers)
            if live > len(self.loop_pool) and not self._live_warned:
                self._live_warned = True
                logger.warning(
                    f"{live} shard buffers are live, host memory use grows with this "
                    + "count. Consider a smaller shard size or writing coordinates in "
                    + "an order that completes shards sooner."
                )

        # Copy outside the lock — chunk regions are disjoint so concurrent _stage_chunk
        # calls on the same buffer do not conflict. pending_copies > 0 prevents
        # async_flush from starting setitem while this copy is in flight.
        local_slice = tuple(
            slice(s.start - r.start, s.stop - r.start)
            for s, r in zip(array_slice, buffer.region)
        )
        buffer.data[local_slice] = data

        # The lock is held only for bookkeeping, never across an await, so a large
        # flush on one thread cannot stall staging on another
        should_flush = False
        with self._shard_lock:
            buffer.pending_copies -= 1
            buffer.mark(array_slice)
            if buffer.claimed:
                # Claimed by async_flush while our copy was running; if we are the
                # last copy it left for us to flush
                if buffer.pending_copies == 0 and buffer.pending_flush:
                    should_flush = True
            elif buffer.remaining > 0:
                pass  # shard not yet full
            else:
                # Shard complete and unclaimed — we flush it
                buffer.claimed = True
                self._shard_buffers.pop(key, None)
                self._flushed_shards.add(key)
                should_flush = True

        if should_flush:
            await self._flush_buffer(name, zarray, key, buffer)

    async def _acquire_flush_slot(self, current: concurrent.futures.Future) -> None:
        """Waits until fewer than `max_inflight_shards` flushes are running

        Every concurrent flush holds its shard buffer plus whatever copies Zarr's
        sharding codec makes while encoding it, so unbounded flush concurrency is
        unbounded host memory. Waits on the oldest running flush rather than blocking
        the thread, since the flushes run across several event loops.

        Parameters
        ----------
        current : concurrent.futures.Future
            Future of the flush that is being admitted, completed by the caller
        """
        while True:
            with self._shard_lock:
                self._inflight_flushes = [
                    f for f in self._inflight_flushes if not f.done()
                ]
                if len(self._inflight_flushes) < self.max_inflight_shards:
                    self._inflight_flushes.append(current)
                    return
                oldest = self._inflight_flushes[0]
            try:
                await asyncio.wrap_future(oldest)
            except Exception as e:
                logger.debug(f"Flush waited on by the shard slot gate failed ({e})")

    async def _flush_buffer(
        self,
        name: str,
        zarray: Any,
        key: tuple[str, tuple[int, ...]],
        buffer: _ShardBuffer,
    ) -> None:
        """Writes a shard buffer out to the store

        Flushes of the same shard are chained so they cannot overlap, which matters on
        the merge path where each write is a read-modify-write of the whole shard.
        Flushes of different shards run concurrently up to `max_inflight_shards`.

        Parameters
        ----------
        name : str
            Array name
        zarray : zarr.AsyncArray
            Array to write into, must belong to the calling loop's Zarr group
        key : tuple[str, tuple[int, ...]]
            Buffer key, the array name and shard grid index
        buffer : _ShardBuffer
            Buffer to write, must already be claimed by the caller
        """
        with self._shard_lock:
            previous = self._shard_flush_futures.get(key)
            current: concurrent.futures.Future = concurrent.futures.Future()
            self._shard_flush_futures[key] = current

        try:
            if previous is not None and not previous.done():
                try:
                    await asyncio.wrap_future(previous)
                except Exception as e:
                    # Only ordering matters here, the failure itself is raised by
                    # whichever write originally scheduled that flush
                    logger.debug(
                        f"Preceding flush of shard {key[1]} of array {name} failed "
                        + f"({e}), continuing with this flush"
                    )

            # Admitted only after the same shard ordering wait above, so a flush
            # never holds a slot while waiting on another flush that needs one
            await self._acquire_flush_slot(current)

            if buffer.preexisting:
                if buffer.remaining > 0 and name not in self._merge_warned:
                    self._merge_warned.add(name)
                    logger.warning(
                        f"Writing into shards of array '{name}' that are already "
                        + "present in the store, these writes fall back to a "
                        + "read-modify-write of the entire shard. This happens when "
                        + "`close()` / `flush()` is called mid run or when restarting "
                        + "into an existing store with shards left incomplete."
                    )
                regions = buffer.filled_regions()
            else:
                # Fast path, the whole shard in one write with no read of prior state
                regions = [(buffer.region, buffer.data)]

            for region, values in regions:
                await zarray.setitem(region, values)
        finally:
            with self._shard_lock:
                if self._shard_flush_futures.get(key) is current:
                    del self._shard_flush_futures[key]
            current.set_result(None)

    async def async_flush(self) -> None:
        """Writes out every shard buffer that is still incomplete

        Shards that never filled are written with the array fill value in the positions
        that were never supplied, which reads back identically to an unwritten chunk.
        """
        with self._shard_lock:
            pending = list(self._shard_buffers.items())
            self._shard_buffers.clear()
            # Claim all buffers and add keys to _flushed_shards atomically so any
            # _stage_chunk that probes after this lock sees the key as flushed and
            # does not open a fresh preexisting=False buffer that would clobber the
            # write this flush is about to make.
            #
            # For buffers with copies still in flight (pending_copies > 0) we cannot
            # call setitem yet — the numpy copy is still writing into buffer.data.
            # Set pending_flush instead: the last completing copy will flush those.
            to_flush = []
            for key, buffer in pending:
                buffer.claimed = True
                self._flushed_shards.add(key)
                if buffer.pending_copies == 0:
                    to_flush.append((key, buffer))
                else:
                    buffer.pending_flush = True

        if not to_flush:
            return

        logger.debug(f"Flushing {len(to_flush)} incomplete shard buffers")
        array_names = {key[0] for key, _ in to_flush}
        zarrays = {name: await self.root.get(name) for name in array_names}
        await asyncio.gather(
            *[
                self._flush_buffer(key[0], zarrays[key[0]], key, buffer)
                for key, buffer in to_flush
            ]
        )

    def flush(self) -> None:
        """Drains in flight writes and writes out every incomplete shard buffer

        Draining first ensures no write is still accumulating into a buffer that is
        about to be flushed. All in flight writes are waited on even when one of
        them failed — a raise on the first error would abandon the rest mid write —
        and the first error is raised after the drain.
        """
        first_error: BaseException | None = None
        if self.io_futures:
            # Detach the list first so a cancelled future cannot leave drained
            # writes behind, and so the buffer flush below always runs
            io_futures, self.io_futures = self.io_futures, []
            concurrent.futures.wait(io_futures)
            for io_future in io_futures:
                try:
                    io_future.result()
                except BaseException as e:  # noqa: BLE001
                    if first_error is None:
                        first_error = e
        fsspec.asyn.sync(self.loop, self.async_flush)
        if first_error is not None:
            raise first_error

    def _limit_pool_size(self, max_pool_size: int) -> None:
        """Helper function to limit the number of parallel io processes

        Counts operations that are still running, not operations that have been
        submitted. This matters when sharding, where most writes only copy into a
        shard buffer and finish immediately while one in every shard's worth of
        writes performs the actual IO. Counting submissions would let a shard larger
        than the pool serialize every flush against the one before it.

        Parameters
        ----------
        max_pool_size : int
            Max number of in flight io futures allowed
        """
        pending = []
        for io_future in self.io_futures:
            if io_future.done():
                # Surfaces any error the write failed with, a completed future that
                # is never resulted swallows its exception
                io_future.result()
            else:
                pending.append(io_future)
        self.io_futures = pending

        while len(self.io_futures) > max_pool_size:
            logger.debug("In IO thread pool throttle, limiting ")
            # Waits for whichever write finishes first rather than the oldest one.
            # When sharding, writes that only fill a buffer finish quickly while the
            # write that flushes a shard takes far longer, so waiting on the head of
            # the queue would stall the caller on the slowest operation and serialize
            # every flush against the one before it
            done, not_done = concurrent.futures.wait(
                self.io_futures, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for io_future in done:
                io_future.result()
            self.io_futures = [f for f in self.io_futures if f in not_done]

    def __contains__(self, item: str) -> bool:
        """Checks if item in Zarr Group.

        Parameters
        ----------
        item : str
        """
        return bool(fsspec.asyn.sync(self.loop, self.root.contains, item))

    def __getitem__(self, item: str) -> Any:
        """Gets item in Zarr Group, flushing pending writes first.

        `self.root` is an AsyncGroup whose arrays cannot be indexed from
        synchronous code, so a separate synchronous handle is opened. Without the
        flush that handle would not see writes still in flight on a pool thread,
        nor chunks still buffered in an incomplete shard. Note flushing writes out
        incomplete shards, so later writes into those shards fall back to a read
        modify write. Intended for inspection, not for reads in a hot write loop.

        Parameters
        ----------
        item : str
        """
        if self.io_futures or self._shard_buffers:
            self.flush()
        return self._sync_root()[item]

    def __len__(self) -> int:
        """Gets length of Zarr Group."""
        return len(self._sync_root())

    def __iter__(self) -> Iterator:
        """Return an iterator over Zarr Group member names."""
        return iter(self._sync_root())

    def _sync_root(self) -> Any:
        """Synchronous handle on the same store, backing the read side of the API"""
        return zarr.open(store=self.root.store, mode="r", use_consolidated=False)

    @property
    def store(self) -> Any:
        """Underlying Zarr store, e.g. for `zarr.consolidate_metadata(io.store)`"""
        return self.root.store

    @property
    def write_blocks(self) -> dict[str, int]:
        """Largest chunk or shard extent per dimension over the stored data arrays

        A shard is written as a whole, so it is the smallest unit two writers can
        update independently, and distributed writers must not share one.
        """
        root = self._sync_root()
        blocks: dict[str, int] = {}
        for name, dims in self._arrays.items():
            array = root[name]
            extents = array.shards or array.chunks
            for dim, extent in zip(dims, extents):
                blocks[str(dim)] = max(blocks.get(str(dim), 0), int(extent))
        return blocks

    @property
    def coords(self) -> CoordSystem:
        """Coordinate arrays of the store, read back from it.

        `ZarrBackend` accumulates this as arrays are added; here the store is the
        single source of truth, which also keeps it correct when the store was
        created by another process.
        """
        return fsspec.asyn.sync(self.loop, self._read_coords)

    async def _read_coords(self) -> CoordSystem:
        arrays = {name: array async for name, array in self.root.arrays()}
        dims_of = {
            name: list(array.metadata.dimension_names or [])
            for name, array in sorted(arrays.items())
        }
        # Data arrays carry the dimension order, a self named coordinate array
        # carries none. Those seed nothing and are appended after, otherwise a
        # store holding only coordinate arrays would report no coordinates at all.
        dim_order: list[str] = []
        for name, dims in dims_of.items():
            if dims == [name]:
                continue
            for dim in dims:
                if dim not in dim_order:
                    dim_order.append(dim)
        for name, dims in dims_of.items():
            if dims == [name] and name not in dim_order:
                dim_order.append(name)

        coords: CoordSystem = OrderedDict()
        for dim in dim_order:
            if dim in arrays:
                coords[dim] = await arrays[dim].getitem(slice(None))
        return coords

    def add_array(self, template: xr.DataArray) -> None:
        """Create storage for the arrays a template describes

        Creates the dimension and auxiliary coordinate arrays, then one data array
        per ``variable`` label (or one named after the template when it has no
        ``variable`` dimension). Writes never create arrays: several processes
        writing the same array for the first time would all see it as absent and
        race on creation, so the schema is created up front, from one process.
        Re-adding an identical array is a no-op, so resumed runs and every rank of
        a distributed job can call this unconditionally.

        Parameters
        ----------
        template : xr.DataArray
            Concrete coordinate signature; field values are never read. Along a
            dimension of `parallel_coords` the template must hold exactly the values
            given at construction, in order, since those size the stored arrays.

        Raises
        ------
        ValueError
            If the template is not concrete, names no array, collides with a
            coordinate, disagrees with a stored coordinate or dimension, or holds
            different labels than `parallel_coords` along a parallel dimension
        """
        if self._closed:
            raise RuntimeError("Cannot add arrays to a closed AsyncZarrBackend")
        plan = plan_arrays(template, self._coords)
        self._check_parallel_extent(template, plan)
        clashes = set(map(str, plan.coords)).intersection(self._arrays)
        if clashes:
            raise ValueError(f"Coordinates collide with arrays: {sorted(clashes)}")
        for name in plan.names:
            stored = self._arrays.get(name)
            if stored is None:
                continue
            if tuple(stored) != tuple(plan.dims):
                raise ValueError(
                    f"Array '{name}' exists with dimensions {tuple(stored)}"
                )
            if tuple(stored.values()) != plan.shape:
                raise ValueError(
                    f"Array '{name}' exists with shape {tuple(stored.values())}"
                )
        # Coordinates that are not dimension coordinates, such as the latitude and
        # longitude of a curvilinear grid, are listed in a CF `coordinates` attribute
        auxiliary = tuple(
            str(key)
            for key, value in template.coords.items()
            if key not in template.dims and "variable" not in value.dims
        )
        fsspec.asyn.sync(self.loop, self._create_arrays, plan, auxiliary)
        for key, variable in plan.coords.items():
            self._cache_coord(key, variable)
        for name in plan.names:
            self._arrays[name] = dict(zip(plan.dims, plan.shape))

    def _check_parallel_extent(self, template: xr.DataArray, plan: ArrayPlan) -> None:
        """Requires parallel dimensions to hold their construction values, in order

        `parallel_coords` holds the complete value set of every parallel dimension,
        so a template that disagrees would create an array that later writes could
        not be located in.

        Parameters
        ----------
        template : xr.DataArray
            Template being added
        plan : ArrayPlan
            Storage the template requires

        Raises
        ------
        ValueError
            If a parallel dimension of the template is unlabelled or holds different
            labels than `parallel_coords`
        """
        for dim, values in self.parallel_coords.items():
            if dim not in plan.dims:
                continue
            labels = None
            if dim in template.coords:  # compare time labels in one unit
                labels = _match_unit(
                    dim, np.asarray(template.coords[dim].values), np.asarray(values)
                )
            if labels is None or not pd.Index(labels).equals(
                pd.Index(np.asarray(values))
            ):
                raise ValueError(
                    f"Parallel dimension '{dim}' must hold the values given to "
                    "`parallel_coords` at construction, in order; they size the "
                    "stored arrays"
                )

    def write(self, x: xr.DataArray) -> None:
        """Write a field at the positions its coordinate labels identify

        Along a dimension of `parallel_coords` the field may hold any subset of the
        store's labels; every other dimension must be written in full (see the write
        restriction in the class docstring). Writes are chunk aligned, so parallel
        steps never share a chunk.

        Parameters
        ----------
        x : xr.DataArray
            NumPy-, CuPy- or Torch-backed field holding the dimensions of its target
            arrays in store order. It is never modified; in non-blocking mode the
            payload is copied before returning so callers may reuse their buffers.

        Raises
        ------
        ValueError
            If an array was not created by `add_array`, the dimensions differ, a
            label is unknown or duplicated, or a non-parallel dimension is written
            in part
        RuntimeError
            If the backend is closed
        """
        writes = self._plan_write(x, copy=not self.blocking)

        # Threads are cycled based on rotating index, pretty crude but works
        self._limit_pool_size(len(self.loop_pool) - 1)
        future = asyncio.run_coroutine_threadsafe(
            asyncio.wait_for(
                self._write(
                    writes,
                    self.zarr_pool[self.pool_index],
                    self.fs_pool[self.pool_index],
                ),
                timeout=self.async_timeout,
            ),
            self.loop_pool[self.pool_index],
        )

        if self.blocking:
            future.result()
        else:
            self.io_futures.append(future)
            self.pool_index = (self.pool_index + 1) % len(self.loop_pool)

    async def async_write(self, x: xr.DataArray) -> None:
        """Async write of a field, the coroutine behind :meth:`write`

        Warning
        -------
        Unlike the non-blocking ``write``, no copy of the data is made here.
        The payload must not be mutated or re-allocated until this coroutine
        completes — scheduling it as a task while stepping a state tensor in
        place will silently store the mutated values.

        Parameters
        ----------
        x : xr.DataArray
            Field to write, see :meth:`write`
        """
        await self._write(self._plan_write(x, copy=False), self.root, self.fs)

    def _plan_write(self, x: xr.DataArray, copy: bool) -> list[_Write]:
        """Validates a field and maps its labels to stored positions

        Nothing is written and no array created here, so an invalid write leaves the
        store untouched.

        Parameters
        ----------
        x : xr.DataArray
            Field to write. It is never modified

        Returns
        -------
        list[_Write]
            One entry per target array: its name, the stored positions of each
            dimension (None spans the whole axis) and the host memory payload

        Raises
        ------
        ValueError
            If the field does not match the store, or writes a non-parallel
            dimension in part
        RuntimeError
            If the backend is closed
        """
        if self._closed:
            raise RuntimeError("Cannot write to a closed AsyncZarrBackend")

        writes: list[_Write] = []
        for name, indexers, field in plan_write(x, self._arrays, self._coord_values):
            positions: dict[Hashable, np.ndarray | None] = {}
            for dim, size in self._arrays[name].items():
                if dim in self.parallel_coords:
                    positions[dim] = _positions(indexers[dim], size)
                elif not _spans_axis(indexers[dim], size):
                    raise ValueError(
                        f"Dimension '{dim}' of array '{name}' is not in "
                        "`parallel_coords`, so it is a single chunk and must be "
                        f"written in full ({size} labels); partial writes of such "
                        "dimensions are not supported for thread safety reasons"
                    )
                else:
                    positions[dim] = None
            # Host memory payload, moved off the device here rather than on a pool
            # thread so a CuPy or Torch payload is never touched after write returns
            values = field.e2s.as_numpy().values
            if copy:
                # The caller may reuse or release the field the moment write returns
                values = values.copy()
            writes.append((name, positions, values))
        return writes

    async def _write(
        self,
        writes: list[_Write],
        zs: AsyncGroup,
        fs: fsspec.AbstractFileSystem | None,
    ) -> None:
        """Writes planned chunks into the store

        Parameters
        ----------
        writes : list[_Write]
            Planned array writes from :meth:`_plan_write`
        zs : zarr.AsyncGroup
            Zarr store to use
        fs : fsspec.AbstractFileSystem | None
            File system to use (relevant for session creation); None for
            obstore-backed stores, which manage their own sessions
        """
        # If fsspec store has a aiohttp session, collect it so we can then close it
        # manually... (fs is None on the object-store path, which manages its own)
        # https://s3fs.readthedocs.io/en/latest/#async
        session = None
        if fs is not None:
            try:
                session = await fs.set_session(refresh=True)
            except AttributeError:
                pass

        tasks = []
        for name, positions, values in writes:
            zarray = await zs.get(name)
            spec = self._shard_specs.get(name)
            # One write per element of the parallel dimensions, which are chunked
            # with a size of one, so each write covers whole chunks only
            axes = [
                (
                    [(slice(None), slice(None))]
                    if indices is None
                    else [
                        (slice(i, i + 1), slice(int(index), int(index) + 1))
                        for i, index in enumerate(indices)
                    ]
                )
                for indices in positions.values()
            ]
            for chunk in itertools.product(*axes):
                input_slice = tuple(pair[0] for pair in chunk)
                array_slice = tuple(pair[1] for pair in chunk)
                if spec is None:
                    # Unsharded, one chunk is one object so it is written directly
                    tasks.append(
                        asyncio.create_task(
                            zarray.setitem(array_slice, values[input_slice])
                        )
                    )
                else:
                    # Sharded, accumulate in host memory and write once the shard is
                    # complete so each shard object is written exactly once
                    tasks.append(
                        asyncio.create_task(
                            self._stage_chunk(
                                name, zarray, spec, array_slice, values[input_slice]
                            )
                        )
                    )
        logger.debug(f"Writing {len(tasks)} chunks to {len(writes)} Zarr arrays")
        # Every single chunk is written async...
        await asyncio.gather(*tasks)
        if session:
            await session.close()

    def close(self) -> None:
        """Flush pending writes and reject later ones

        Cleans up any remaining io processes that are currently running. Should be
        called explicitly at the end of an inference workflow to ensure all data has
        been written. Repeated calls are no-ops and the store stays readable.

        When sharding is enabled this also writes out any shard that never filled. Note
        that calling `flush()` mid run and then writing into the same shards again
        forces a read-modify-write of those shards.
        """
        if self._closed:
            return
        self._closed = True
        # Clean up process pool and write out any partially filled shards
        self.flush()

    def __del__(self) -> None:
        if not hasattr(self, "io_futures"):
            return
        if len(self.io_futures) > 0 or len(self._shard_buffers) > 0:
            logger.warning(
                f"IO object found {len(self.io_futures)} in flight processes and "
                + f"{len(self._shard_buffers)} buffered shards, cleaning up. "
                + "Call `close()` manually to avoid this warning"
            )
            self.close()
