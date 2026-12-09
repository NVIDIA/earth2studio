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
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import sleep
from typing import Any

import numpy as np
import xarray as xr
from loguru import logger
from tqdm import tqdm

from earth2studio.data.utils import (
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
    Additional information on the data repository, registration, and authentication can
    be referenced here:

    - https://cds.climate.copernicus.eu/how-to-api

    Note
    ----
    Variables on the 137 model levels (suffix ``k``, e.g. ``t137k``) are retrieved
    from the ``reanalysis-era5-complete`` dataset, interpolated by CDS to the 0.25
    degree grid. This dataset is served from the MARS tape archive, requests can
    queue considerably longer than for the single and pressure level datasets,
    and the preliminary data of the most recent months is not included.

    Humidity and the cloud and precipitation water contents agree with the 0.25
    degree model level store of :py:class:`earth2studio.data.ARCO_ERA5` to rounding
    precision. Temperature and wind are archived as spherical harmonics and are
    brought to the grid differently by the two sources: on the lowest levels
    temperature differs by up to a few kelvin at single grid points on steep
    terrain, and the wind components differ in the grid rows next to the poles.

    - https://confluence.ecmwf.int/display/CKB/How+to+download+ERA5

    Badges
    ------
    region:global dataclass:reanalysis dataset:era5 product:wind product:precip product:temp product:atmos provider:copernicus
    """

    MAX_BYTE_SIZE = 20000000
    MODEL_LEVEL_DATASET = "reanalysis-era5-complete"
    # Vertical coordinate in the GRIB files of the datasets with several levels
    LEVEL_COORDS = {
        "reanalysis-era5-pressure-levels": "isobaricInhPa",
        MODEL_LEVEL_DATASET: "hybrid",
    }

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

        # Fetch index file for requested time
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
                    level_coord = self.LEVEL_COORDS[request.dataset]
                    da[0, index] = modifier(
                        grib.sel({level_coord: float(level)}).values
                    )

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

    def _request_body(
        self, time: datetime, dataset_name: str, variable: str, level: list[str]
    ) -> dict[str, Any]:
        """Assembles the CDS request for one variable at one time

        Parameters
        ----------
        time : datetime
            Date time to fetch
        dataset_name : str
            CDS dataset of the variable
        variable : str
            CDS variable name, or the ECMWF parameter id for model levels
        level : list[str]
            Pressure or model levels to fetch, ignored for single level variables

        Returns
        -------
        dict[str, Any]
            Request body
        """
        if dataset_name == self.MODEL_LEVEL_DATASET:
            # MARS request, the native spectral / reduced Gaussian fields are
            # interpolated to the 0.25 degree grid
            return {
                "class": "ea",
                "expver": "1",
                "stream": "oper",
                "type": "an",
                "levtype": "ml",
                "param": variable,
                "levelist": "/".join(level),
                "date": time.strftime("%Y-%m-%d"),
                "time": time.strftime("%H:00:00"),
                "grid": "0.25/0.25",
            }
        rbody: dict[str, Any] = {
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
        return rbody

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

        sha = hashlib.sha256(
            f"{dataset_name}_{variable}_{'_'.join(level)}_{time}".encode()
        )
        filename = sha.hexdigest()

        cache_path = os.path.join(self.cache, filename)

        if not pathlib.Path(cache_path).is_file():
            if variable == "total_precipitation_06":
                # tp06 is a special case, its not in CDS but used by several models
                # so this specific case handle for this one variable, so intercept this
                self._download_cds_tp06_grib_cached(time, cache_path)
                return cache_path
            else:
                rbody = self._request_body(time, dataset_name, variable, level)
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
