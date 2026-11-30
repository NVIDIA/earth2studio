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

import functools
import hashlib
import json
import os
import pathlib
import shutil
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, NamedTuple
from urllib.parse import urlsplit

import numpy as np
import pygrib
import xarray as xr
from loguru import logger
from obstore.store import AzureStore, HTTPStore
from tqdm.asyncio import tqdm

from earth2studio.data.utils import (
    AsyncReadableStore,
    _sync_async,
    atomic_write_bytes,
    datasource_cache_root,
    gather_with_concurrency,
    obstore_read_range,
    prep_data_inputs,
    prep_forecast_inputs,
    prep_member_inputs,
)
from earth2studio.grids import with_grid_metadata
from earth2studio.lexicon import AIFSLexicon, IFSLexicon
from earth2studio.lexicon.ecmwf import (
    AIFS_ACCUMULATION_HOURS,
    IFS_ACCUMULATION_HOURS,
    ECMWFOpenDataLexicon,
)
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import (
    LeadTimeArray,
    MemberArray,
    TimeArray,
    VariableArray,
)

try:
    import certifi
    import ecmwf.opendata as opendata
    from obstore.auth.planetary_computer import (
        PlanetaryComputerAsyncCredentialProvider,
    )
except ImportError:
    OptionalDependencyFailure("data")
    certifi = None
    opendata = None
    PlanetaryComputerAsyncCredentialProvider = None

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)


class _GribFile(NamedTuple):
    """GRIB file of the open data: all fields of one time and step of a stream"""

    time: datetime
    step: int
    wave: bool


@dataclass
class ECMWFOpenDataAsyncTask:
    """Small helper struct for Async tasks"""

    data_array_indices: tuple[int, int, int]
    time: datetime
    lead_time: timedelta
    previous_lead_time: timedelta | None
    variable: str
    levtype: str
    level: str | list[str]
    modifier: Callable


@check_optional_dependencies()
class _ECMWFOpenDataSource(ABC):
    """Baseclass for ECMWF open data sources

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    model: str, optional
        Model to fetch data for, by default "ifs".
    fc_type: str, optional
        Forecast type (e.g., deterministic, control, perturbed). For possible options
        refer to ECMWF's open data Python SDK, by default "fc".
    members: list[int], optional
        List of ensemble members used if perturb forcast is requested. By default [0].
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Note
    ----
    Client download logs remain visible when setting verbose to False. To hide them
    process-wide, run the following:
    ```
    import ecmwf.opendata.client as opendata_client
    from functools import partial
    from multiurl.base import NoBar

    opendata_client.download = partial(opendata_client.download, progress_bar=NoBar)
    ```
    """

    LAT = np.linspace(90, -90, 721)
    LON = np.linspace(0, 359.75, 1440)
    LEXICON: type[ECMWFOpenDataLexicon]
    ACCUMULATION_HOURS: dict[str, int] = {}
    # GRIB files read at the same time when fetching fields with multi-range
    # reads. The mirrors throttle by request rate, so this is kept low
    MAX_CONCURRENT_FILES = 4
    # A throttled or failed request is tried again after about 10 s, then twice
    # as long each time up to 120 s between tries
    RETRY_CONFIG: dict[str, Any] = {
        "max_retries": 6,
        "backoff": {
            "init_backoff": timedelta(seconds=10),
            "max_backoff": timedelta(seconds=120),
            "base": 2,
        },
        "retry_timeout": timedelta(minutes=10),
    }
    # Host of the Azure mirror, which needs access tokens
    AZURE_HOST = ".blob.core.windows.net"
    # The first read of a mirror is tried again once, after about a second
    FIRST_READ_RETRY_CONFIG: dict[str, Any] = {
        "max_retries": 1,
        "backoff": {
            "init_backoff": timedelta(seconds=1),
            "max_backoff": timedelta(seconds=2),
            "base": 2,
        },
        "retry_timeout": timedelta(seconds=30),
    }

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        model: Literal["ifs", "aifs-single", "aifs-ens"] = "ifs",
        fc_type: Literal["fc", "cf", "pf"] = "fc",
        members: list[int] = [0],
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        # Optional import not installed error
        if opendata is None:
            raise ImportError(
                "ecmwf-opendata is not installed, install manually or using `pip install earth2studio[data]`"
            )

        self.client = opendata.Client(source=source, model=model, **client_kwargs)
        # Object stores of each mirror, for the multi-range reads, and the
        # mirrors a read has succeeded on
        self._stores: dict[tuple[str, bool], AsyncReadableStore] = {}
        self._reachable: set[str] = set()
        self._fc_type = fc_type
        self._members = members

        self._cache = cache
        self._tmp_cache_hash: str | None = None
        self._verbose = verbose
        self.async_timeout = async_timeout

        # Model name for caching and logging
        if model == "ifs":
            if fc_type == "fc":
                self._model = "IFS"
            else:
                self._model = "IFS-ENS"
        elif model == "aifs-single":
            self._model = "AIFS"
        else:
            self._model = "AIFS-ENS"

    @abstractmethod
    def __call__(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve ECMWF data. The child class should override this"""
        pass

    def _call(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Retrieve ECMWF data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, by default None, which fetches the members
            the source was built with.

        Note
        ----
        For peturbed data from ensemble models the returned data array will have an
        extra `ensemble` dimension added to it, which leads when ``member`` is given.

        Returns
        -------
        xr.DataArray
            ECMWF weather data array
        """
        time, lead_time, variable = prep_forecast_inputs(time, lead_time, variable)

        # Make sure input time is valid (synchronous, no IO needed)
        self._validate_time(time)
        self._validate_leadtime(time, lead_time)

        return _sync_async(
            self._ecmwf_fetch,
            time,
            lead_time,
            variable,
            member,
            timeout=self.async_timeout,
        )

    async def _ecmwf_fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Async method to retrieve ECMWF data.

        Without ``member``, fetches the members the source was built with. With it,
        fetches the control member ``0`` and perturbed members ``1`` and up as
        separate requests, and returns them on a leading ``ensemble`` dimension in
        the requested order.
        """
        if member is None:
            return await self._fetch_members(
                time, lead_time, variable, self._fc_type, self._members
            )
        members = [int(m) for m in prep_member_inputs(member)]  # type: ignore[union-attr]
        if any(m < 0 for m in members):
            raise ValueError(f"Invalid {self._model} ensemble members {members}")
        groups: list[tuple[Literal["cf", "pf"], list[int]]] = []
        if 0 in members:
            groups.append(("cf", [0]))
        perturbed = [m for m in members if m > 0]
        if perturbed:
            groups.append(("pf", perturbed))
        arrays = []
        for fc_type, group in groups:
            da = await self._fetch_members(time, lead_time, variable, fc_type, group)
            if "ensemble" not in da.dims:
                da = da.expand_dims(ensemble=np.array(group), axis=3)
            arrays.append(da)
        da = arrays[0] if len(arrays) == 1 else xr.concat(arrays, "ensemble")
        return da.sel(ensemble=np.array(members)).transpose("ensemble", ...)

    async def _fetch_members(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        fc_type: str,
        members: list[int],
    ) -> xr.DataArray:
        """Fetch one forecast type's members."""
        time, lead_time, variable = prep_forecast_inputs(time, lead_time, variable)

        # Make sure input time is valid
        self._validate_time(time)
        self._validate_leadtime(time, lead_time)

        # Create cache dir if doesnt exist
        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Pre-allocate full array (could be made more efficient)
        if not fc_type == "pf":
            xr_array = xr.DataArray(
                data=np.zeros(
                    (
                        len(time),
                        len(lead_time),
                        len(variable),
                        len(self.LAT),
                        len(self.LON),
                    )
                ),
                dims=["time", "lead_time", "variable", "lat", "lon"],
                coords={
                    "time": time,
                    "lead_time": lead_time,
                    "variable": variable,
                    "lat": self.LAT,
                    "lon": self.LON,
                },
            )
        else:
            xr_array = xr.DataArray(
                data=np.zeros(
                    (
                        len(time),
                        len(lead_time),
                        len(variable),
                        len(members),
                        len(self.LAT),
                        len(self.LON),
                    )
                ),
                dims=["time", "lead_time", "variable", "ensemble", "lat", "lon"],
                coords={
                    "time": time,
                    "lead_time": lead_time,
                    "variable": variable,
                    "ensemble": np.array(members),
                    "lat": self.LAT,
                    "lon": self.LON,
                },
            )

        async_tasks = await self._create_tasks(time, lead_time, variable)
        # Download everything that is not cached yet with as few retrieves as
        # possible, the per variable tasks below then read from the cache
        await self._prefetch(async_tasks, fc_type, members)
        func_map = map(
            functools.partial(
                self._download_wrapper,
                xr_array=xr_array,
                fc_type=fc_type,
                members=members,
            ),
            async_tasks,
        )

        await tqdm.gather(
            *func_map,
            desc=f"Fetching {self._model} data",
            disable=(not self._verbose),
        )

        # Delete cache if needed
        if not self._cache:
            shutil.rmtree(self.cache)

        return with_grid_metadata(xr_array, "latlon-0.25deg")

    def _call_analysis(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Retrieve analysis-style data synchronously."""
        return _sync_async(
            self._fetch_analysis,
            time,
            variable,
            member,
            timeout=self.async_timeout,
        )

    async def _fetch_analysis(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Async retrieve analysis-style data, accounting for accumulated aliases."""
        time, variable = prep_data_inputs(time, variable)

        arrays = []
        instant_variables = [v for v in variable if v not in self.ACCUMULATION_HOURS]
        if instant_variables:
            da = await self._ecmwf_fetch(
                time,
                np.array([0], dtype="datetime64[h]"),
                instant_variables,
                member,
            )
            arrays.append(da.isel(lead_time=0).drop_vars("lead_time"))

        accumulation_windows = sorted(
            {
                self.ACCUMULATION_HOURS[v]
                for v in variable
                if v in self.ACCUMULATION_HOURS
            }
        )
        # Fetch previous forecast cycles and fill requested valid times with
        # forecast accumulations.
        for hours in accumulation_windows:
            accumulation_variables = [
                v for v in variable if self.ACCUMULATION_HOURS.get(v) == hours
            ]
            da = await self._ecmwf_fetch(
                [t - timedelta(hours=hours) for t in time],
                [timedelta(hours=hours)],
                accumulation_variables,
                member,
            )
            da = da.isel(lead_time=0).drop_vars("lead_time")
            arrays.append(da.assign_coords(time=time))

        if len(arrays) == 1:
            return arrays[0].sel(variable=variable)

        return xr.concat(arrays, dim="variable").sel(variable=variable)

    async def _create_tasks(
        self,
        time: list[datetime],
        lead_time: list[timedelta],
        variable: list[str],
    ) -> list[ECMWFOpenDataAsyncTask]:
        """Create download tasks.

        Parameters
        ----------
        time : list[datetime]
            Timestamps to be downloaded (UTC).
        lead_time : list[datetime]
            Lead times to be downloaded.
        variable : list[str]
            List of variables to be downloaded.

        Returns
        -------
        list[ECMWFOpenDataAsyncTask]
            List of download tasks.
        """
        tasks: list[ECMWFOpenDataAsyncTask] = []

        for i, t in enumerate(time):
            for j, lt in enumerate(lead_time):
                for k, var in enumerate(variable):
                    try:
                        ifs_name, modifier = self.LEXICON[var]  # type: ignore[index]
                    except KeyError as e:
                        logger.error(f"Variable {var} not found in lexicon")
                        raise e

                    ifs_var, levtype, level = ifs_name.split("::")
                    previous_lead_time = None
                    accumulation_hours = self.ACCUMULATION_HOURS.get(var)
                    if accumulation_hours is not None:
                        accumulation_delta = timedelta(hours=accumulation_hours)
                        if lt < accumulation_delta:
                            raise ValueError(
                                f"Requested lead time {lt} is too short to compute "
                                f"{accumulation_hours}-hour accumulation for {var}"
                            )
                        if lt > accumulation_delta:
                            previous_lead_time = lt - accumulation_delta

                    tasks.append(
                        ECMWFOpenDataAsyncTask(
                            data_array_indices=(i, j, k),
                            time=t,
                            lead_time=lt,
                            previous_lead_time=previous_lead_time,
                            variable=ifs_var,
                            levtype=levtype,
                            level=level,
                            modifier=modifier,
                        )
                    )
        return tasks

    async def _download_wrapper(
        self,
        task: ECMWFOpenDataAsyncTask,
        xr_array: xr.DataArray,
        fc_type: str,
        members: list[int],
    ) -> None:
        """Small wrapper to pack arrays into the DataArray."""

        def read_grib_values(grib_file: str) -> np.ndarray:
            try:
                grbs = pygrib.open(grib_file)
            except Exception as e:
                logger.error(f"Failed to open GRIB file {grib_file}")
                raise e
            try:
                # Handle ensemble (pf) by stacking members in requested order.
                if fc_type == "pf" and len(members) > 0:
                    member_arrays: list[np.ndarray] = []
                    for m in members:
                        msgs = grbs.select(number=m)
                        if not msgs:
                            raise RuntimeError(
                                f"No GRIB messages found for ensemble member {m} "
                                f"in {grib_file}"
                            )
                        member_arrays.append(msgs[0].values)
                    values = np.stack(member_arrays, axis=0)
                else:
                    values = grbs[1].values

                # ECMWF open-data files can start at lon = -180 or 0. Roll so
                # the GRIB files longitude origin
                # (`longitudeOfFirstGridPointInDegrees`) maps to the destination
                # grid index 0 at lon = 0 degrees.
                first_msg = grbs[1]
                lon_first = float(first_msg.longitudeOfFirstGridPointInDegrees)
                lon_inc = float(first_msg.iDirectionIncrementInDegrees)
                if lon_inc == 0.0:
                    raise ValueError(
                        f"iDirectionIncrementInDegrees is 0 in {grib_file}; "
                        "cannot compute longitude roll shift (non-regular grid?)"
                    )
                n_lon = len(self.LON)
                shift_px = int(round(lon_first / lon_inc)) % n_lon
                if shift_px != 0:
                    values = np.roll(values, shift=shift_px, axis=-1)
                return values
            except Exception as e:
                logger.error(f"Failed to read data from GRIB file {grib_file}")
                raise e
            finally:
                grbs.close()

        grib_file = await self._download_ifs_grib_cached(
            time=task.time,
            lead_time=task.lead_time,
            variable=task.variable,
            levtype=task.levtype,
            level=task.level,
            fc_type=fc_type,
            members=members,
        )
        values = read_grib_values(grib_file)

        if task.previous_lead_time is not None:
            previous_grib_file = await self._download_ifs_grib_cached(
                time=task.time,
                lead_time=task.previous_lead_time,
                variable=task.variable,
                levtype=task.levtype,
                level=task.level,
                fc_type=fc_type,
                members=members,
            )
            values = values - read_grib_values(previous_grib_file)

        xr_array[task.data_array_indices] = task.modifier(values)

    def _cache_path(
        self,
        time: datetime,
        lead_time: timedelta,
        variable: str,
        levtype: str,
        level: str | list[str],
        fc_type: str,
        members: list[int],
    ) -> str:
        """Cache file of one variable at one time and lead time."""
        if isinstance(level, str):
            level = [level]

        hash_parts = [
            time,
            lead_time,
            variable,
            levtype,
            *level,
            fc_type,
            *members,
        ]
        filename = hashlib.sha256(
            "_".join(str(x) for x in hash_parts).encode()
        ).hexdigest()
        return os.path.join(self.cache, filename)

    async def _prefetch(
        self,
        tasks: Sequence[ECMWFOpenDataAsyncTask],
        fc_type: str,
        members: list[int],
    ) -> None:
        """Download the fields of all tasks that are not cached yet with few requests.

        A retrieve of the open data client downloads the index of the GRIB file
        it reads from and then one byte range per field, and the retrieves of
        this source run one after the other. Here the index of every GRIB file
        is read once and all fields needed from the file are fetched with one
        multi-range read. Each field is written to the same cache file a
        retrieve of that field alone would produce, which the tasks then read.
        Fields that cannot be fetched this way are retrieved one by one
        afterwards.

        Parameters
        ----------
        tasks : Sequence[ECMWFOpenDataAsyncTask]
            Download tasks, each one variable at one time and lead time
        fc_type : str
            Forecast type of the request, one of "fc", "cf" or "pf"
        members : list[int]
            Ensemble members of the request, used for perturbed forecasts
        """
        # Cache file of each (parameter, level) to fetch, per GRIB file
        files: dict[_GribFile, dict[tuple[str, str], str]] = defaultdict(dict)
        for task in tasks:
            for lead_time in (task.lead_time, task.previous_lead_time):
                if lead_time is None or isinstance(task.level, list):
                    continue
                path = self._cache_path(
                    task.time,
                    lead_time,
                    task.variable,
                    task.levtype,
                    task.level,
                    fc_type,
                    members,
                )
                if not pathlib.Path(path).is_file():
                    grib_file = _GribFile(
                        task.time,
                        int(lead_time.total_seconds() // 3600),
                        task.levtype == "wave",
                    )
                    level = task.level if task.levtype in ("pl", "sl") else ""
                    files[grib_file][(task.variable, level)] = path
        if not files:
            return

        results = await gather_with_concurrency(
            [
                self._fetch_fields(grib_file, targets, fc_type, members)
                for grib_file, targets in files.items()
            ],
            max_workers=self.MAX_CONCURRENT_FILES,
        )
        errors = [result for result in results if result is not None]
        if errors:
            # Batching is an optimization, the per variable retrieves still work
            logger.warning(
                f"Batched {self._model} download failed for {len(errors)} of "
                f"{len(files)} GRIB files ({type(errors[0]).__name__}: {errors[0]}), "
                "retrieving the remaining variables one by one"
            )

    async def _fetch_fields(
        self,
        grib_file: _GribFile,
        targets: dict[tuple[str, str], str],
        fc_type: str,
        members: list[int],
    ) -> Exception | None:
        """Fetch fields of one GRIB file into the cache with a multi-range read.

        Parameters
        ----------
        grib_file : _GribFile
            GRIB file to read from
        targets : dict[tuple[str, str], str]
            Cache file of each (parameter, level) to fetch, the level is empty
            for fields without levels
        fc_type : str
            Forecast type of the request
        members : list[int]
            Ensemble members of the request, used for perturbed forecasts

        Returns
        -------
        Exception | None
            The error if the file could not be read, so that one failing file
            does not stop the others
        """
        try:
            request: dict[str, Any] = {
                "date": grib_file.time,
                "type": fc_type,
                "step": grib_file.step,
            }
            if grib_file.wave:
                request["stream"] = "wave"
            # The client resolves the mirror, stream and file naming of a request
            (url,) = self.client._get_urls(request, target=None, use_index=False).urls
            root, key = self._split_url(url)
            # The first read of a mirror gives up quickly, so that a mirror
            # that cannot be reached does not hold up the retrieves. The index
            # is read first anyway, this adds no request.
            store = self._store(root, patient=root in self._reachable)
            index = await obstore_read_range(store, os.path.splitext(key)[0] + ".index")
            self._reachable.add(root)

            # Byte ranges (start, end) that make up each cache file
            numbers = {str(number) for number in members}
            ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for line in index.decode().splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                param, level = entry.get("param"), entry.get("levelist", "")
                path = targets.get((param, level)) or targets.get((param, ""))
                if (
                    path is not None
                    and entry.get("type") == fc_type
                    and entry.get("step") == str(grib_file.step)
                    and (fc_type != "pf" or entry.get("number") in numbers)
                ):
                    start = int(entry["_offset"])
                    ranges[path].append((start, start + int(entry["_length"])))
            # Fields the index does not hold completely are left to the retrieves
            expected = len(numbers) if fc_type == "pf" else 1
            complete = {
                path: sorted(spans)
                for path, spans in ranges.items()
                if len(spans) >= expected
            }
            if not complete:
                return None

            # obstore merges neighbouring ranges and reads them in parallel
            spans = sorted({span for spans in complete.values() for span in spans})
            buffers = await self._store(root).get_ranges_async(
                key,
                starts=[start for start, _ in spans],
                ends=[end for _, end in spans],
            )
            messages = dict(zip(spans, buffers))
            for path, spans in complete.items():
                # Messages in file order, as a retrieve of this field writes them
                atomic_write_bytes(
                    path, b"".join(bytes(messages[span]) for span in spans)
                )
        except Exception as error:
            return error
        return None

    def _store(self, root: str, patient: bool = True) -> AsyncReadableStore:
        """Object store of a mirror.

        Parameters
        ----------
        root : str
            Root of the mirror as returned by ``_split_url``, e.g.
            ``https://data.ecmwf.int``
        patient : bool, optional
            Wait long between the tries of a failed request (``RETRY_CONFIG``),
            by default True. Otherwise give up within seconds
            (``FIRST_READ_RETRY_CONFIG``).

        Returns
        -------
        AsyncReadableStore
            Store of the mirror, one per mirror and kind
        """
        if (root, patient) not in self._stores:
            # Trust the certificate authorities the open data client trusts
            # (certifi) on top of the ones of the system: older systems do not
            # know the authority of the ECMWF portal
            with open(certifi.where()) as file:
                root_certificates = file.read()
            options: dict[str, Any] = {
                "client_options": {
                    "pool_max_idle_per_host": str(4 * self.MAX_CONCURRENT_FILES),
                    "root_certificate": root_certificates,
                    "connect_timeout": "10s",
                },
                "retry_config": (
                    self.RETRY_CONFIG if patient else self.FIRST_READ_RETRY_CONFIG
                ),
            }
            parts = urlsplit(root)
            if parts.netloc.endswith(self.AZURE_HOST):
                # The container on Azure is read with access tokens of the
                # Planetary Computer, which obstore fetches and renews
                credentials = PlanetaryComputerAsyncCredentialProvider(
                    account_name=parts.netloc.split(".")[0],
                    container_name=parts.path.strip("/"),
                )
                store = AzureStore(credential_provider=credentials, **options)
            else:
                store = HTTPStore.from_url(root, **options)
            self._stores[(root, patient)] = store
        return self._stores[(root, patient)]

    def _split_url(self, url: str) -> tuple[str, str]:
        """Split the URL of a file into the root of its mirror and its key.

        Parameters
        ----------
        url : str
            URL of a file on a mirror

        Returns
        -------
        tuple[str, str]
            Root of the mirror (scheme and host, on Azure also the container)
            and the key of the file below it
        """
        parts = urlsplit(url)
        root, key = f"{parts.scheme}://{parts.netloc}", parts.path.lstrip("/")
        if parts.netloc.endswith(self.AZURE_HOST):
            container, _, key = key.partition("/")
            root = f"{root}/{container}"
        return root, key

    async def _download_ifs_grib_cached(
        self,
        time: datetime,
        lead_time: timedelta,
        variable: str,
        levtype: str,
        level: str | list[str],
        fc_type: str,
        members: list[int],
    ) -> str:
        """Download GRIB2 file to (temporary) cache."""
        if isinstance(level, str):
            level = [level]

        cache_path = self._cache_path(
            time, lead_time, variable, levtype, level, fc_type, members
        )

        if not pathlib.Path(cache_path).is_file():
            request: dict[str, Any] = {
                "date": time,
                "type": fc_type,  # "fc", "cf", "pf"
                "param": variable,
                # "levtype": levtype, # NOTE: Commenting this out fixes what seems to be a bug with Opendata API on soil levels
                "step": int(lead_time.total_seconds() // 3600),
                "target": cache_path,
            }
            if levtype == "pl" or levtype == "sl":  # Pressure levels or soil levels
                request["levelist"] = level
            if levtype == "wave":  # Wave variables from wave stream
                request["stream"] = "wave"
            if fc_type == "pf":
                request["number"] = members
            # Download, no await asyncio.to_thread, just let opendata be the bottle neck
            self.client.retrieve(request)

        return cache_path

    def _validate_time(self, times: list[datetime]) -> None:
        """Verify all times are valid based on offline knowledge.
        The child class should override this method as needed.

        Parameters
        ----------
        times : list[datetime]
            List of date times to fetch data for.
        """
        pass

    def _validate_leadtime(
        self, times: list[datetime], lead_times: list[timedelta]
    ) -> None:
        """Verify all lead times are valid based on offline knowledge.
        The child class should override this method as needed.

        Parameters
        ----------
        times : list[datetime]
            List of date times to fetch data for.
        lead_times : list[timedelta]
            List of lead times to fetch data for.
        """
        pass

    @property
    def cache(self) -> str:
        """Get the appropriate cache location."""
        cache_dir = (
            self._model.lower() + "-opendata"
        )  # note that model is not part of cache hash
        cache_location = os.path.join(datasource_cache_root(), cache_dir)

        if not self._cache:
            if self._tmp_cache_hash is None:
                # First access for temp cache: create a random suffix to avoid collisions
                self._tmp_cache_hash = uuid.uuid4().hex[:8]
            return os.path.join(
                cache_location, f"tmp_{cache_dir}_{self._tmp_cache_hash}"
            )

        return cache_location


# =============
# Child classes
# =============


class IFS(_ECMWFOpenDataSource):
    """Integrated forecast system (IFS) HRES initial state (analysis) data source on an
    equirectangular grid at 0.25 degree resolution. IFS is a forecast model developed by
    ECMWF. Data for the most recent 4 days can be retrieved from ECMWF's servers
    (source `ecmwf`). Historical data is available through the AWS and Google
    Cloud mirrors (sources `aws` and `google`).

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Accumulated variables are provided from previous forecast cycles using forecast
    predictions that verify at the requested analysis time.

    Additional information on the data repository can be referenced here:

    - https://github.com/ecmwf/ecmwf-opendata
    - https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF%2Bopen%2Bdata%2Breal-time%2Bforecasts%2Bfrom%2BIFS%2Band%2BAIFS
    - https://registry.opendata.aws/ecmwf-forecasts/
    - https://console.cloud.google.com/storage/browser/ecmwf-open-data/

    Badges
    ------
    region:global dataclass:analysis dataset:ifs product:wind product:precip product:temp product:atmos provider:ecmwf
    """

    LEXICON = IFSLexicon
    ACCUMULATION_HOURS = IFS_ACCUMULATION_HOURS

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        super().__init__(
            source=source,
            model="ifs",
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            client_kwargs=client_kwargs,
        )

    def __call__(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve IFS data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.

        Returns
        -------
        xr.DataArray
            IFS analysis data array
        """
        return self._call_analysis(time, variable)

    async def fetch(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Async method to retrieve IFS analysis data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.

        Returns
        -------
        xr.DataArray
            IFS analysis data array.
        """
        return await self._fetch_analysis(time, variable)

    def _validate_time(self, times: list[datetime]) -> None:
        """Verify all times are valid based on offline knowledge.

        Parameters
        ----------
        times : list[datetime]
            List of date times to fetch data for.
        """
        validate_time(
            self._model, self.client.source, times, min_time=datetime(2024, 3, 1)
        )


class IFS_FX(_ECMWFOpenDataSource):
    """Integrated forecast system (IFS) HRES forecast data source on an equirectangular
    grid at 0.25 degree resolution. IFS is a forecast model developed by
    ECMWF. Data for the most recent 4 days can be retrieved from ECMWF's servers
    (source `ecmwf`). Historical data is available through the AWS and Google
    Cloud mirrors (sources `aws` and `google`).

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://github.com/ecmwf/ecmwf-opendata
    - https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF%2Bopen%2Bdata%2Breal-time%2Bforecasts%2Bfrom%2BIFS%2Band%2BAIFS
    - https://registry.opendata.aws/ecmwf-forecasts/
    - https://console.cloud.google.com/storage/browser/ecmwf-open-data/

    Badges
    ------
    region:global dataclass:simulation dataset:ifs product:wind product:precip product:temp product:atmos provider:ecmwf
    """

    LEXICON = IFSLexicon
    ACCUMULATION_HOURS = IFS_ACCUMULATION_HOURS

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        super().__init__(
            source=source,
            model="ifs",
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            client_kwargs=client_kwargs,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve IFS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.

        Returns
        -------
        xr.DataArray
            IFS forecast data array
        """
        return self._call(time, lead_time, variable)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Async method to retrieve IFS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.

        Returns
        -------
        xr.DataArray
            IFS forecast data array.
        """
        return await super()._ecmwf_fetch(time, lead_time, variable)

    def _validate_time(self, times: list[datetime]) -> None:
        validate_time(
            self._model, self.client.source, times, min_time=datetime(2024, 3, 1)
        )

    def _validate_leadtime(
        self,
        times: list[datetime],
        lead_times: list[timedelta],
    ) -> None:
        validate_leadtime(self._model, lead_times, interval=3, max_lead_time=360)

        for delta in lead_times:
            hours = int(delta.total_seconds() // 3600)
            if any([time.hour in [6, 18] for time in times]) and hours > 144:
                # Shorter rollouts for forecasts starting at 06Z, 18Z
                raise ValueError(
                    f"Requested lead time {delta} can not be more than 144 hours for {self._model} starting at 06Z, 18Z"
                )
            if hours > 144 and not hours % 6 == 0:
                raise ValueError(
                    f"Requested lead time {delta} needs to be 6 hour interval for {self._model} after hour 144"
                )


class IFS_ENS(_ECMWFOpenDataSource):
    """Integrated forecast system (IFS) ensemble (ENS) initial state data source on an
    equirectangular grid at 0.25 degree resolution. IFS is a forecast model developed by
    ECMWF. Data for the most recent 4 days can be retrieved from ECMWF's servers
    (source `ecmwf`). Historical data is available through the AWS and Google
    Cloud mirrors (sources `aws` and `google`).

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    member: int, optional
        Ensemble member id to use when a request names no ``member``. If
        0 the control forecast will be requested, if greater than 0 perturbed
        ensemble member will be requested, by default 1.
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Accumulated variables are provided from previous forecast cycles using forecast
    predictions that verify at the requested analysis time.

    Additional information on the data repository can be referenced here:

    - https://github.com/ecmwf/ecmwf-opendata
    - https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF%2Bopen%2Bdata%2Breal-time%2Bforecasts%2Bfrom%2BIFS%2Band%2BAIFS
    - https://registry.opendata.aws/ecmwf-forecasts/
    - https://console.cloud.google.com/storage/browser/ecmwf-open-data/

    Badges
    ------
    region:global dataclass:analysis dataset:ifs product:wind product:precip product:temp product:atmos provider:ecmwf
    """

    LEXICON = IFSLexicon
    ACCUMULATION_HOURS = IFS_ACCUMULATION_HOURS

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        member: int = 1,
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        fc_type: Literal["cf", "pf"]
        if member == 0:
            fc_type = "cf"  # control forecast
            logger.warning(
                "ECMWF open-data may no longer offer the control member "
                "via IFS ENS. If this fails, try another member index."
            )
        elif member > 0:
            fc_type = "pf"  # perturbed forecast
        else:
            raise ValueError(f"Invalid member id provide {member}")

        super().__init__(
            source=source,
            model="ifs",
            fc_type=fc_type,
            members=[member],
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            client_kwargs=client_kwargs,
        )

    def __call__(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Retrieve IFS ENS data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, ``0`` for the control and ``1`` and up
            for perturbed members, returned on a leading ``ensemble`` dimension in
            this order, by default None, which fetches the member the source was
            built with and drops the dimension.

        Returns
        -------
        xr.DataArray
            IFS ENS initial state data array.
        """
        da = self._call_analysis(time, variable, member)
        if member is None and "ensemble" in da.dims:
            da = da.isel(ensemble=0).drop_vars("ensemble")
        return da

    async def fetch(  # type: ignore[override]
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Async method to retrieve IFS ENS initial state data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, ``0`` for the control and ``1`` and up
            for perturbed members, returned on a leading ``ensemble`` dimension in
            this order, by default None, which fetches the member the source was
            built with and drops the dimension.

        Returns
        -------
        xr.DataArray
            IFS ENS initial state data array.
        """
        da = await self._fetch_analysis(time, variable, member)
        if member is None and "ensemble" in da.dims:
            da = da.isel(ensemble=0).drop_vars("ensemble")
        return da

    def _validate_time(self, times: list[datetime]) -> None:
        validate_time(
            self._model, self.client.source, times, min_time=datetime(2024, 3, 1)
        )

    def _validate_leadtime(
        self,
        times: list[datetime],
        lead_times: list[timedelta],
    ) -> None:
        validate_leadtime(self._model, lead_times, interval=3, max_lead_time=360)

        for delta in lead_times:
            hours = int(delta.total_seconds() // 3600)
            if any([time.hour in [6, 18] for time in times]) and hours > 144:
                # Shorter rollouts for forecasts starting at 06Z, 18Z
                raise ValueError(
                    f"Requested lead time {delta} can not be more than 144 hours for {self._model} starting at 06Z, 18Z"
                )
            if hours > 144 and not hours % 6 == 0:
                raise ValueError(
                    f"Requested lead time {delta} needs to be 6 hour interval for {self._model} after hour 144"
                )


class IFS_ENS_FX(_ECMWFOpenDataSource):
    """Integrated forecast system (IFS) ensemble (ENS) forecast data source on an
    equirectangular grid at 0.25 degree resolution. IFS is a forecast model developed by
    ECMWF. Data for the most recent 4 days can be retrieved from ECMWF's servers
    (source `ecmwf`). Historical data is available through the AWS and Google
    Cloud mirrors (sources `aws` and `google`).

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    member: int, optional
        Ensemble member id to use when a request names no ``member``. If
        0 the control forecast will be requested, if greater than 0 perturbed
        ensemble member will be requested, by default 1.
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://github.com/ecmwf/ecmwf-opendata
    - https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF%2Bopen%2Bdata%2Breal-time%2Bforecasts%2Bfrom%2BIFS%2Band%2BAIFS
    - https://registry.opendata.aws/ecmwf-forecasts/
    - https://console.cloud.google.com/storage/browser/ecmwf-open-data/

    Badges
    ------
    region:global dataclass:simulation dataset:ifs product:wind product:precip product:temp product:atmos provider:ecmwf
    """

    LEXICON = IFSLexicon
    ACCUMULATION_HOURS = IFS_ACCUMULATION_HOURS

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        member: int = 1,
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        fc_type: Literal["cf", "pf"]
        if member == 0:
            fc_type = "cf"  # control forecast
            logger.warning(
                "ECMWF open-data may no longer offer the control member "
                "via IFS ENS. If this fails, try another member index."
            )
        elif member > 0:
            fc_type = "pf"  # perturbed forecast
        else:
            raise ValueError(f"Invalid member id provide {member}")

        super().__init__(
            source=source,
            model="ifs",
            fc_type=fc_type,
            members=[member],
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            client_kwargs=client_kwargs,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Retrieve IFS ENS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, ``0`` for the control and ``1`` and up
            for perturbed members, returned on a leading ``ensemble`` dimension in
            this order, by default None, which fetches the member the source was
            built with and drops the dimension.

        Returns
        -------
        xr.DataArray
            IFS ENS forecast data array
        """
        da = self._call(time, lead_time, variable, member)
        if member is None and "ensemble" in da.dims:
            da = da.isel(ensemble=0).drop_vars("ensemble")
        return da

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Async method to retrieve IFS ENS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, ``0`` for the control and ``1`` and up
            for perturbed members, returned on a leading ``ensemble`` dimension in
            this order, by default None, which fetches the member the source was
            built with and drops the dimension.

        Returns
        -------
        xr.DataArray
            IFS ENS forecast data array.
        """
        da = await super()._ecmwf_fetch(time, lead_time, variable, member)
        if member is None and "ensemble" in da.dims:
            da = da.isel(ensemble=0).drop_vars("ensemble")
        return da

    def _validate_time(self, times: list[datetime]) -> None:
        validate_time(
            self._model, self.client.source, times, min_time=datetime(2024, 3, 1)
        )

    def _validate_leadtime(
        self,
        times: list[datetime],
        lead_times: list[timedelta],
    ) -> None:

        validate_leadtime(self._model, lead_times, interval=3, max_lead_time=360)

        for delta in lead_times:
            hours = int(delta.total_seconds() // 3600)
            if any([time.hour in [6, 18] for time in times]) and hours > 144:
                # Shorter rollouts for forecasts starting at 06Z, 18Z
                raise ValueError(
                    f"Requested lead time {delta} can not be more than 144 hours for {self._model} starting at 06Z, 18Z"
                )
            if hours > 144 and not hours % 6 == 0:
                raise ValueError(
                    f"Requested lead time {delta} needs to be 6 hour interval for {self._model} after hour 144"
                )


class AIFS_FX(_ECMWFOpenDataSource):
    """Artificial intelligence forecast system (AIFS) SINGLE forecast data on an
    equirectangular grid at 0.25 degree resolution. AIFS is an AI forecast model
    developed by ECMWF. Data for the most recent 4 days can be retrieved from ECMWF's
    servers (source `ecmwf`). Historical data is available through the AWS and Google
    Cloud mirrors (sources `aws` and `google`).

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://github.com/ecmwf/ecmwf-opendata
    - https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF%2Bopen%2Bdata%2Breal-time%2Bforecasts%2Bfrom%2BIFS%2Band%2BAIFS
    - https://registry.opendata.aws/ecmwf-forecasts/
    - https://console.cloud.google.com/storage/browser/ecmwf-open-data/

    Badges
    ------
    region:global dataclass:simulation dataset:aifs product:wind product:precip product:temp product:atmos provider:ecmwf
    """

    LEXICON = AIFSLexicon
    ACCUMULATION_HOURS = AIFS_ACCUMULATION_HOURS

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        super().__init__(
            source=source,
            model="aifs-single",
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            client_kwargs=client_kwargs,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Retrieve AIFS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.

        Returns
        -------
        xr.DataArray
            AIFS forecast data array
        """
        return self._call(time, lead_time, variable)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Async method to retrieve AIFS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.

        Returns
        -------
        xr.DataArray
            AIFS forecast data array.
        """
        return await super()._ecmwf_fetch(time, lead_time, variable)

    def _validate_time(self, times: list[datetime]) -> None:
        validate_time(
            self._model, self.client.source, times, min_time=datetime(2025, 7, 1, 6)
        )

    def _validate_leadtime(
        self, times: list[datetime], lead_times: list[timedelta]
    ) -> None:
        validate_leadtime(self._model, lead_times, interval=6, max_lead_time=360)


class AIFS_ENS_FX(_ECMWFOpenDataSource):
    """Artificial intelligence forecast system (AIFS) ENS forecast data on an
    equirectangular grid at 0.25 degree resolution. AIFS is an AI forecast model
    developed by ECMWF. Data for the most recent 4 days can be retrieved from ECMWF's
    servers (source `ecmwf`). Historical data is available through the AWS and Google
    Cloud mirrors (sources `aws` and `google`).

    Parameters
    ----------
    source : str, optional
        Open-data mirror to fetch from: "aws", "ecmwf", "azure", or "google".
        By default "aws".
    member: int, optional
        Ensemble member id to use when a request names no ``member``. If
        0 the control forecast will be requested, if greater than 0 perturbed
        ensemble member will be requested, by default 0.
    cache : bool, optional
        Cache data source in local memory, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout: int, optional
        Time in seconds after which the download will be cancelled if not finished
        successfully, by default 600.
    client_kwargs: dict[str, Any], optional
        Additional keyword arguments passed to ``ecmwf.opendata.Client``,
        by default {}.

    Warning
    -------
    This is a remote data source and can potentially download a large amount of data
    to your local machine for large requests.

    Note
    ----
    Additional information on the data repository can be referenced here:

    - https://github.com/ecmwf/ecmwf-opendata
    - https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF%2Bopen%2Bdata%2Breal-time%2Bforecasts%2Bfrom%2BIFS%2Band%2BAIFS
    - https://registry.opendata.aws/ecmwf-forecasts/
    - https://console.cloud.google.com/storage/browser/ecmwf-open-data/

    Badges
    ------
    region:global dataclass:simulation dataset:aifs product:wind product:precip product:temp product:atmos provider:ecmwf
    """

    LEXICON = AIFSLexicon
    ACCUMULATION_HOURS = AIFS_ACCUMULATION_HOURS

    def __init__(
        self,
        source: Literal["aws", "ecmwf", "azure", "google"] = "aws",
        member: int = 0,
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        client_kwargs: dict[str, Any] = {},
    ):
        fc_type: Literal["cf", "pf"]
        if member == 0:
            fc_type = "cf"  # control forecast
        elif member > 0:
            fc_type = "pf"  # perturbed forecast
        else:
            raise ValueError(f"Invalid member id provide {member}")

        super().__init__(
            source=source,
            model="aifs-ens",
            fc_type=fc_type,
            members=[member],
            cache=cache,
            verbose=verbose,
            async_timeout=async_timeout,
            client_kwargs=client_kwargs,
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Retrieve AIFS ENS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, ``0`` for the control and ``1`` and up
            for perturbed members, returned on a leading ``ensemble`` dimension in
            this order, by default None, which fetches the member the source was
            built with and drops the dimension.

        Returns
        -------
        xr.DataArray
            AIFS ENS forecast data array
        """
        da = self._call(time, lead_time, variable, member)
        if member is None and "ensemble" in da.dims:
            da = da.isel(ensemble=0).drop_vars("ensemble")
        return da

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        lead_time: timedelta | list[timedelta] | LeadTimeArray,
        variable: str | list[str] | VariableArray,
        member: int | list[int] | MemberArray | None = None,
    ) -> xr.DataArray:
        """Async method to retrieve AIFS ENS forecast data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        lead_time: timedelta | list[timedelta] | LeadTimeArray
            Forecast lead times to fetch.
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in the data lexicon.
        member : int | list[int] | MemberArray, optional
            Ensemble members to fetch, ``0`` for the control and ``1`` and up
            for perturbed members, returned on a leading ``ensemble`` dimension in
            this order, by default None, which fetches the member the source was
            built with and drops the dimension.

        Returns
        -------
        xr.DataArray
            AIFS ENS forecast data array
        """
        da = await super()._ecmwf_fetch(time, lead_time, variable, member)
        if member is None and "ensemble" in da.dims:
            da = da.isel(ensemble=0).drop_vars("ensemble")
        return da

    def _validate_time(self, times: list[datetime]) -> None:
        validate_time(
            self._model, self.client.source, times, min_time=datetime(2025, 7, 1, 6)
        )

    def _validate_leadtime(
        self, times: list[datetime], lead_times: list[timedelta]
    ) -> None:
        validate_leadtime(self._model, lead_times, interval=6, max_lead_time=360)


def validate_time(
    model: str,
    source: str,
    times: list[datetime],
    min_time: datetime,
) -> None:
    """Verify all times are valid based on offline knowledge.

    Parameters
    ----------
    model : str
        Model name.
    source : str
        ECMWF client source.
    times : list[datetime]
        List of date times to fetch data for.
    min_time : datetime
        Earliest available datetime.
    """
    for time in times:
        if not (time - datetime(1900, 1, 1)).total_seconds() % 21600 == 0:
            raise ValueError(
                f"Requested start time {time} needs to be 6-hour interval for {model}"
            )

        if time < min_time:
            raise ValueError(
                f"Requested start time {time} needs to be at least {min_time} for {model}"
            )

        if source == "ecmwf":
            if (datetime.now() - time).days > 4:
                raise ValueError(
                    f"Requested start time {time} needs to be within the past 4 days for {model} with source ECMWF"
                )


def validate_leadtime(
    model: str,
    lead_times: list[timedelta],
    interval: int,
    max_lead_time: int,
) -> None:
    """Verify all lead times are valid based on offline knowledge.

    Parameters
    ----------
    model : str
        Model name.
    lead_times : list[timedelta]
        List of lead times to fetch data for.
    interval : int
        Required lead time interval in hours.
    max_lead_time : timedelta
        Maximum available lead time in hours.
    """

    for delta in lead_times:
        # See https://github.com/ecmwf/ecmwf-opendata?tab=readme-ov-file#time-steps
        # But there seem to be some inaccuracies, e.g., HRES is available up to hour 360
        # See S3: aws s3 ls --no-sign-request s3://ecmwf-forecasts/20251016/06z/aifs-single/0p25/oper/
        hours = int(delta.total_seconds() // 3600)

        if not delta.total_seconds() % 3600 == 0 or not hours % interval == 0:
            raise ValueError(
                f"Requested lead time {delta} needs to be {interval}-hour interval for {model}"
            )

        if hours > max_lead_time:
            raise ValueError(
                f"Requested lead time {delta} cannot be more than {max_lead_time} hours for {model}"
            )
