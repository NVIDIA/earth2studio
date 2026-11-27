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

import hashlib
import os
import pathlib
import shutil
import uuid
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import sleep
from typing import Any

import numpy as np
import pygrib
import xarray as xr
from loguru import logger
from tqdm import tqdm

from earth2studio.data.utils import (
    atomic_write_bytes,
    datasource_cache_root,
    prep_data_inputs,
)
from earth2studio.grids import with_grid_metadata
from earth2studio.lexicon import CDS_ERA5Lexicon
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.type import TimeArray, VariableArray

try:
    import cdsapi
except ImportError:
    OptionalDependencyFailure("data")
    cdsapi = None

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)

# GRIB parameter ids of the CDS variables. A batched download holds many
# variables in one grib file, the parameter id tells which message belongs to
# which variable. Variables missing here are requested one by one.
# https://codes.ecmwf.int/grib/param-db/
CDS_PARAM_IDS: dict[str, int] = {
    "100m_u_component_of_wind": 228246,
    "100m_v_component_of_wind": 228247,
    "10m_u_component_of_wind": 165,
    "10m_v_component_of_wind": 166,
    "10m_wind_gust_since_previous_post_processing": 49,
    "2m_dewpoint_temperature": 168,
    "2m_temperature": 167,
    "geopotential": 129,
    "land_sea_mask": 172,
    "mean_sea_level_pressure": 151,
    "relative_humidity": 157,
    "sea_surface_temperature": 34,
    "skin_temperature": 235,
    "slope_of_sub_gridscale_orography": 163,
    "soil_temperature_level_1": 139,
    "soil_temperature_level_2": 170,
    "specific_humidity": 133,
    "standard_deviation_of_orography": 160,
    "surface_pressure": 134,
    "temperature": 130,
    "total_column_water": 136,
    "total_column_water_vapour": 137,
    "total_precipitation": 228,
    "u_component_of_wind": 131,
    "v_component_of_wind": 132,
    "vertical_velocity": 135,
    "volumetric_soil_water_layer_1": 39,
    "volumetric_soil_water_layer_2": 40,
}


@dataclass
class CDS_ERA5Request:
    """CDS_ERA5 Request data class"""

    dataset: str
    time: datetime
    variable: str
    levels: list[str]
    modifiers: list[Callable]
    indices: list[int]
    ids: list[str]


@check_optional_dependencies()
class CDS_ERA5:
    """ERA5 reanalysis data served from the Climate Data Store (CDS). This data source
    requires users to have a CDS API access key which can be obtained for free on the CDS
    webpage.

    Parameters
    ----------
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
    A CDS request waits in a queue, so a call sends as few requests as it can
    without asking for fields it does not need: per dataset (single levels,
    pressure levels) one request for all variables, levels and times whose years,
    months, days and hours form a full cross product (for example the same hours
    on several days, or the same day and hour of several months or years), queued
    together. Pass all times of interest in one call rather than calling once per
    time.

    Note
    ----
    Additional information on the data repository, registration, and authentication can
    be referenced here:

    - https://cds.climate.copernicus.eu/how-to-api

    Badges
    ------
    region:global dataclass:reanalysis dataset:era5 product:wind product:precip product:temp product:atmos provider:copernicus
    """

    MAX_BYTE_SIZE = 20000000
    # Largest number of fields (variable x level x time) asked for in one CDS
    # request, about 2 MB each. Larger requests are split by day.
    MAX_FIELDS_PER_REQUEST = 1000
    CDS_LAT = np.linspace(90, -90, 721)
    CDS_LON = np.linspace(0, 359.75, 1440)

    def __init__(self, cache: bool = True, verbose: bool = True):
        self._cache = cache
        self._verbose = verbose
        self._cds_client: Any | None = None

    @property
    def cds_client(self) -> Any:
        """Lazily initialize the CDS API client on first access.

        This allows cache hits to succeed without requiring CDS API credentials
        or network access, enabling use in air-gapped environments with
        pre-populated caches.
        """
        if self._cds_client is None:
            if cdsapi is None:
                raise ImportError(
                    "cdsapi is required for CDS. "
                    "Install with: pip install 'earth2studio[data]'"
                )
            self._cds_client = cdsapi.Client(
                debug=False, quiet=True, wait_until_complete=False
            )
        return self._cds_client

    @cds_client.setter
    def cds_client(self, value: Any) -> None:
        """Allow setting a custom CDS API client for testing or injection."""
        self._cds_client = value

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
    ) -> xr.DataArray:
        """Function to get data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            String, list of strings or array of strings that refer to variables to
            return. Must be in CDS_ERA5Lexicon.

        Returns
        -------
        xr.DataArray
            ERA5 weather data array from CDS_ERA5
        """
        time, variable = prep_data_inputs(time, variable)

        # Create cache dir if doesnt exist
        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Make sure input time is valid
        self._validate_time(time)

        # Download everything that is not cached yet with as few CDS requests
        # as possible, the per time fetch below then reads from the cache
        self._prefetch(time, variable)

        data_arrays = []
        for t0 in time:
            data_array = self.fetch_cds_dataarray(t0, variable)
            data_arrays.append(data_array)

        # Delete cache if needed
        if not self._cache:
            shutil.rmtree(self.cache)

        return xr.concat(data_arrays, dim="time")

    def fetch_cds_dataarray(
        self,
        time: datetime,
        variables: list[str],
    ) -> xr.DataArray:
        """Retrieves CDS data array for given date time by fetching variable grib files
        using the cdsapi package and combining grib files into a single data array.

        Parameters
        ----------
        time : datetime
            Date time to fetch
        variables : list[str]
            list of atmospheric variables to fetch. Must be supported in CDS_ERA5Lexicon

        Returns
        -------
        xr.DataArray
            CDS data array for given date time
        """
        # Build requests for this time
        if isinstance(variables, str):
            variables = [variables]
        requests = self._build_requests(time, variables)
        # pbar = tqdm(
        #     total=len(requests),
        #     desc=f"Fetching CDS_ERA5 for {time}",
        #     disable=(not self._verbose),
        # )

        # Fetch process for getting data off CDS
        def _fetch_process(
            request: CDS_ERA5Request, rank: int, return_dict: dict
        ) -> None:
            logger.debug(
                f"Fetching CDS grib file for variable: {request.variable} at {request.time} with {len(request.levels)} levels"
            )
            grib_file = self._download_cds_grib_cached(
                request.time, request.dataset, request.variable, request.levels
            )
            return_dict[i] = grib_file

        return_dict: dict[int, Any] = {}
        for i, request in enumerate(requests):
            _fetch_process(request, i, return_dict)

        # manager = mp.Manager()
        # return_dict = manager.dict()
        # processes = []
        # for i, request in enumerate(requests):
        #     process = mp.Process(target=_fetch_process, args=(request, i, return_dict))
        #     processes.append(process)
        #     process.start()

        # # wait for all processes to complete
        # for process in processes:
        #     process.join()
        #     pbar.update(1)

        da = xr.DataArray(
            data=np.empty((1, len(variables), len(self.CDS_LAT), len(self.CDS_LON))),
            dims=["time", "variable", "lat", "lon"],
            coords={
                "time": [time],
                "variable": variables,
                "lat": self.CDS_LAT,
                "lon": self.CDS_LON,
            },
        )

        for i, request in enumerate(requests):
            # Open into xarray data-array, TODO pygrib
            grib = xr.open_dataarray(
                return_dict[i], engine="cfgrib", backend_kwargs={"indexpath": ""}
            )
            for level, index, modifier in zip(
                request.levels, request.indices, request.modifiers
            ):
                if len(grib.values.shape) == 2:
                    da[0, index] = modifier(grib.values)
                else:
                    da[0, index] = modifier(grib.sel(isobaricInhPa=float(level)).values)

        return with_grid_metadata(da, "latlon-0.25deg")

    def _validate_time(self, times: list[datetime]) -> None:
        """Verify if date time is valid for CDS_ERA5.

        Parameters
        ----------
        times : list[datetime]
            list of date times to fetch data
        """
        for time in times:
            if not (time - datetime(1900, 1, 1)).total_seconds() % 3600 == 0:
                raise ValueError(
                    f"Requested date time {time} needs to be 1 hour interval for CDS_ERA5"
                )

            if time < datetime(year=1940, month=1, day=1):
                raise ValueError(
                    f"Requested date time {time} needs to be after January 1st, 1940 for CDS_ERA5"
                )

            # if not self.available(time):
            #     raise ValueError(f"Requested date time {time} not available in CDS_ERA5")

    def _build_requests(
        self, time: datetime, variables: list[str]
    ) -> list[CDS_ERA5Request]:
        """Builds list of CDS request objects. Compiles different pressure levels for
        a given variable into a single request"""
        requests: dict[str, CDS_ERA5Request] = {}
        for i, variable in enumerate(variables):
            # Convert from Nvidia variable ID to CDS id and modifier
            try:
                cds_name, modifier = CDS_ERA5Lexicon[variable]  # type: ignore[misc]
            except KeyError as e:
                logger.error(f"variable id {variable} not found in CDS_ERA5Lexicon")
                raise e

            dataset_name, cds_variable, level = cds_name.split("::")
            request_id = f"{dataset_name}-{cds_variable}"
            if request_id in requests:
                requests[request_id].levels.append(level)
                requests[request_id].modifiers.append(modifier)
                requests[request_id].indices.append(i)
                requests[request_id].ids.append(variable)
            else:
                requests[request_id] = CDS_ERA5Request(
                    dataset=dataset_name,
                    time=time,
                    variable=cds_variable,
                    levels=[level],
                    modifiers=[modifier],
                    indices=[i],
                    ids=[variable],
                )
        return list(requests.values())

    def _cache_path(
        self, time: datetime, dataset_name: str, variable: str, level: Sequence[str]
    ) -> str:
        """Cache file of one variable at one time, holding the given levels"""
        sha = hashlib.sha256(
            f"{dataset_name}_{variable}_{'_'.join(level)}_{time}".encode()
        )
        return os.path.join(self.cache, sha.hexdigest())

    def _prefetch(self, times: list[datetime], variables: list[str]) -> None:
        """Downloads the fields that are not cached yet with few CDS requests

        A CDS request waits in a queue, so the number of requests sets the
        download time. Variables of the same dataset that need the same levels
        and times are therefore asked for in one request, over all times, and
        the requests are queued together. The grib file of each request is cut
        into the same per variable and time cache files a single request would
        produce, which the per time fetch then reads. Fields a batched request
        does not deliver are requested one by one afterwards.

        Parameters
        ----------
        times : list[datetime]
            Date times to fetch
        variables : list[str]
            Variables to fetch
        """
        # Cache files to fill: path -> (dataset, CDS variable, levels, time)
        files: dict[str, tuple[str, str, tuple[str, ...], datetime]] = {}

        def add(dataset: str, name: str, levels: Sequence[str], t: datetime) -> None:
            path = self._cache_path(t, dataset, name, levels)
            if name in CDS_PARAM_IDS and not pathlib.Path(path).is_file():
                files[path] = (dataset, name, tuple(levels), t)

        for time in times:
            for request in self._build_requests(time, variables):
                if request.variable != "total_precipitation_06":
                    add(request.dataset, request.variable, request.levels, time)
                elif not pathlib.Path(
                    self._cache_path(
                        time, request.dataset, request.variable, request.levels
                    )
                ).is_file():
                    # tp06 is summed from the six hourly fields up to time
                    for hours in range(6):
                        add(
                            "reanalysis-era5-single-levels",
                            "total_precipitation",
                            [""],
                            time - timedelta(hours=hours),
                        )
        if not files:
            return

        try:
            batches = self._plan_batches(files)
            logger.debug(
                f"Fetching {len(files)} CDS fields with {len(batches)} requests"
            )
            self._download_batches(batches)
        except Exception as error:
            # Batching is an optimization, the per variable requests still work
            logger.warning(
                f"Batched CDS download failed ({type(error).__name__}: {error}), "
                "requesting the remaining variables one by one"
            )

    def _plan_batches(
        self, files: dict[str, tuple[str, str, tuple[str, ...], datetime]]
    ) -> list[tuple[str, dict[str, Any], dict[tuple[int, datetime], str]]]:
        """Groups cache files to download into CDS requests

        The variable, level, year, month, day and time lists of a CDS request
        form a cross product. Variables are therefore grouped by dataset, level
        set and time set, and the times of a group are split into blocks whose
        years, months, days and hours form a full cross product: days of a month
        that share the same hours, then months of a year that share the same
        days and hours, then years that share the same months, days and hours.
        A request asks for exactly the fields needed, never for more.

        Parameters
        ----------
        files : dict[str, tuple[str, str, tuple[str, ...], datetime]]
            Dataset, CDS variable, levels and time of each cache file to fill

        Returns
        -------
        list[tuple[str, dict[str, Any], dict[tuple[int, datetime], str]]]
            Dataset, request body and the cache file of each (grib parameter id,
            time) of every request
        """
        # Times and cache files of each variable, per dataset
        variables: dict[tuple[str, str], dict[datetime, str]] = defaultdict(dict)
        levels: dict[tuple[str, str], tuple[str, ...]] = {}
        for path, (dataset, name, level, time) in files.items():
            variables[(dataset, name)][time] = path
            levels[(dataset, name)] = level

        # Variables that share dataset, levels and times go into the same requests
        groups: dict[tuple, list[str]] = defaultdict(list)
        for (dataset, name), by_time in variables.items():
            key = (dataset, tuple(sorted(levels[(dataset, name)])), frozenset(by_time))
            groups[key].append(name)

        batches = []
        for (dataset, level_set, time_set), names in groups.items():
            # Days of one month with the same hours form one block of times
            hours_of_day: dict[tuple[int, int, int], set[int]] = defaultdict(set)
            for time in time_set:
                hours_of_day[(time.year, time.month, time.day)].add(time.hour)
            days_of_month: dict[tuple[int, int, tuple[int, ...]], list[int]] = (
                defaultdict(list)
            )
            for (year, month, day), day_hours in sorted(hours_of_day.items()):
                days_of_month[(year, month, tuple(sorted(day_hours)))].append(day)
            # Months of one year with the same days and hours share a block
            months_of_year: dict[tuple, list[int]] = defaultdict(list)
            for (year, month, hours), days in sorted(days_of_month.items()):
                months_of_year[(year, tuple(days), hours)].append(month)
            # and so do years with the same months, days and hours
            blocks: dict[tuple, list[int]] = defaultdict(list)
            for (year, days, hours), months in sorted(months_of_year.items()):
                blocks[(tuple(months), days, hours)].append(year)

            fields_per_time = len(names) * len(level_set)
            for (months, days, hours), years in blocks.items():
                for part in self._split_block(
                    years, list(months), list(days), fields_per_time * len(hours)
                ):
                    body: dict[str, Any] = {
                        "variable": sorted(names),
                        "product_type": "reanalysis",
                        "year": part[0],
                        "month": part[1],
                        "day": part[2],
                        "time": [f"{hour:02d}:00" for hour in hours],
                        "format": "grib",
                        "download_format": "unarchived",
                    }
                    if dataset == "reanalysis-era5-pressure-levels":
                        body["pressure_level"] = list(level_set)
                    targets = {
                        (CDS_PARAM_IDS[name], time): variables[(dataset, name)][time]
                        for name in names
                        for year in part[0]
                        for month in part[1]
                        for day in part[2]
                        for hour in hours
                        for time in [datetime(year, month, day, hour)]
                    }
                    batches.append((dataset, body, targets))
        return batches

    def _split_block(
        self, years: list[int], months: list[int], days: list[int], fields_per_day: int
    ) -> list[tuple[list[int], list[int], list[int]]]:
        """Splits a block of times into requests within ``MAX_FIELDS_PER_REQUEST``

        Parameters
        ----------
        years : list[int]
            Years of the block
        months : list[int]
            Months of the block
        days : list[int]
            Days of the block
        fields_per_day : int
            Number of fields the request holds per day

        Returns
        -------
        list[tuple[list[int], list[int], list[int]]]
            Years, months and days of each request
        """
        limit = self.MAX_FIELDS_PER_REQUEST
        if fields_per_day * len(days) * len(months) * len(years) <= limit:
            return [(years, months, days)]
        if len(years) > 1:
            return [
                part
                for year in years
                for part in self._split_block([year], months, days, fields_per_day)
            ]
        if len(months) > 1:
            return [
                part
                for month in months
                for part in self._split_block(years, [month], days, fields_per_day)
            ]
        step = max(1, limit // fields_per_day)
        return [(years, months, days[i : i + step]) for i in range(0, len(days), step)]

    def _download_batches(
        self,
        batches: list[tuple[str, dict[str, Any], dict[tuple[int, datetime], str]]],
    ) -> None:
        """Queues all batched CDS requests, then downloads and splits each result

        Parameters
        ----------
        batches : list[tuple[str, dict[str, Any], dict[tuple[int, datetime], str]]]
            Dataset, request body and cache files of each request, see
            ``_plan_batches``
        """
        # Queue every request first, so they wait in the CDS queue together
        pending = {
            i: self.cds_client.retrieve(dataset, body)
            for i, (dataset, body, _) in enumerate(batches)
        }
        failures: list[str] = []
        while pending:
            for i, result in list(pending.items()):
                result.update()
                reply = result.reply
                logger.debug(
                    f"Request ID:{reply['request_id']}, state: {reply['state']}"
                )
                if reply["state"] == "completed":
                    del pending[i]
                    grib_file = os.path.join(
                        self.cache, f"batch_{uuid.uuid4().hex}.grib.part"
                    )
                    try:
                        result.download(grib_file)
                        self._split_batch(
                            grib_file,
                            batches[i][2],
                            len(batches[i][1].get("pressure_level", [""])),
                        )
                    finally:
                        pathlib.Path(grib_file).unlink(missing_ok=True)
                elif reply["state"] == "failed":
                    del pending[i]
                    failures.append(str(reply["error"].get("message")))
            if pending:
                sleep(2.0)
        if failures:
            raise RuntimeError("; ".join(failures))

    def _split_batch(
        self,
        grib_file: str,
        targets: dict[tuple[int, datetime], str],
        n_levels: int = 1,
    ) -> None:
        """Cuts the grib file of a batched request into per variable cache files

        Each cache file receives the messages of one variable at one time (all
        requested levels), as a request for that variable alone would deliver.
        A cache file is only written when the batch holds a message for every
        level of it.

        Parameters
        ----------
        grib_file : str
            Grib file downloaded for a batched request
        targets : dict[tuple[int, datetime], str]
            Cache file of each (grib parameter id, time) in the request
        n_levels : int, optional
            Number of levels requested for each variable, by default 1
        """
        messages: dict[str, list[bytes]] = defaultdict(list)
        grbs = pygrib.open(grib_file)
        try:
            for message in grbs:
                path = targets.get((int(message.paramId), message.validDate))
                if path is None:
                    continue
                messages[path].append(message.tostring())
                # Write a cache file once it is complete, to keep memory low
                if len(messages[path]) == n_levels:
                    atomic_write_bytes(path, b"".join(messages.pop(path)))
        finally:
            grbs.close()

    def _download_cds_grib_cached(
        self,
        time: datetime,
        dataset_name: str,
        variable: str,
        level: str | list[str],
    ) -> str:
        """Downloads grib file from CDS with requested field"""
        if isinstance(level, str):
            level = [level]

        cache_path = self._cache_path(time, dataset_name, variable, level)

        if not pathlib.Path(cache_path).is_file():
            if variable == "total_precipitation_06":
                # tp06 is a special case, its not in CDS but used by several models
                # so this specific case handle for this one variable, so intercept this
                self._download_cds_tp06_grib_cached(time, cache_path)
                return cache_path
            else:
                # Assemble request
                rbody = {
                    "variable": variable,
                    "product_type": "reanalysis",
                    # "date": "2017-12-01/2017-12-02", (could do time range)
                    "year": time.year,
                    "month": time.month,
                    "day": time.day,
                    "time": time.strftime("%H:00"),
                    "format": "grib",
                    "download_format": "unarchived",
                }
                if dataset_name == "reanalysis-era5-pressure-levels":
                    rbody["pressure_level"] = level
                r = self.cds_client.retrieve(dataset_name, rbody)
                # Queue request
                while True:
                    r.update()
                    reply = r.reply
                    logger.debug(
                        f"Request ID:{reply['request_id']}, state: {reply['state']}"
                    )
                    if reply["state"] == "completed":
                        break
                    elif reply["state"] in ("queued", "running"):
                        logger.debug(f"Request ID: {reply['request_id']}, sleeping")
                        sleep(5.0)
                    elif reply["state"] in ("failed",):
                        logger.error(
                            f"CDS request fail for: {dataset_name} {variable} {level} {time}"
                        )
                        logger.error(f"Message: {reply['error'].get('message')}")
                        logger.error(f"Reason: {reply['error'].get('reason')}")
                        raise Exception("%s." % (reply["error"].get("message")))
                    else:
                        sleep(2.0)
                # Download when ready
                r.download(cache_path)

        return cache_path

    def _download_cds_tp06_grib_cached(
        self, time: datetime, cache_path: str
    ) -> None:  # pragma: no cover
        """Download total precipitation values for 6 hours preceding time. Combine
        into single grib file to make 6 hour accumulated precipitation, 'tp06'.

        Parameters
        ----------
        time : datetime
            The time for which to download tp06 data.
        """
        # Download the individual 6-hourly files
        tp_cache_paths = []
        for i in [5, 4, 3, 2, 1, 0]:
            dt = time - timedelta(hours=i)
            tp_cache_path = self._download_cds_grib_cached(
                dt, "reanalysis-era5-single-levels", "total_precipitation", level=[""]
            )
            tp_cache_paths.append(tp_cache_path)

        # Combine into single grib
        tp_data = [
            xr.open_dataarray(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
            for path in tp_cache_paths
        ]
        tp_data[-1].values = np.sum(np.stack([tp.values for tp in tp_data]), axis=0)
        tp06_ds = xr.Dataset({"tp06": tp_data[-1]})
        # Lazy import here to avoid eccodes error, TODO: Pygrib
        from cfgrib.xarray_to_grib import to_grib

        to_grib(tp06_ds, cache_path, no_warn=True, grib_keys={"edition": 2})

    @property
    def cache(self) -> str:
        """Get the appropriate cache location."""
        cache_location = os.path.join(datasource_cache_root(), "cds_era5")
        if not self._cache:
            cache_location = os.path.join(cache_location, "tmp_cds_era5")
        return cache_location


class CDS(CDS_ERA5):
    """Deprecated alias for :class:`CDS_ERA5`."""

    def __init__(self, cache: bool = True, verbose: bool = True) -> None:
        warnings.warn(
            "CDS has been renamed to CDS_ERA5 and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(cache=cache, verbose=verbose)
