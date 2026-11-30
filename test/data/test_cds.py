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

import datetime
import pathlib
import shutil
from unittest.mock import patch

import numpy as np
import pytest

from earth2studio.data import CDS, CDS_ERA5

CDS_API_URL = "https://cds.climate.copernicus.eu/api"

# Live-test deadlines total 225 s across all parameterized cases, leaving 75 s
# of the 300 s file budget for collection, restarts, and the remaining tests.


@pytest.fixture(autouse=True)
def _set_cdsapi_url(monkeypatch):
    """Point cdsapi at the CDS endpoint for all tests in this module."""
    monkeypatch.setenv("CDSAPI_URL", CDS_API_URL)


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time",
    [
        [
            datetime.datetime(year=1971, month=6, day=1, hour=6),
            datetime.datetime(year=2021, month=11, day=23, hour=12),
        ],
        np.array([np.datetime64("2024-01-01T00:00")]),
    ],
)
@pytest.mark.parametrize("variable", ["tcwv", ["sp", "w500"]])
def test_cds_fetch(time, variable):

    ds = CDS_ERA5(cache=False)
    data = ds(time, variable)
    shape = data.shape

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(time, datetime.datetime):
        time = [time]

    assert shape[0] == len(time)
    assert shape[1] == len(variable)
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(variable))


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("2024-01-01T00:00")]),
    ],
)
def test_cds_tp06_fetch(time):

    ds = CDS_ERA5(cache=False)
    data = ds(time, "tp06")
    shape = data.shape

    if isinstance(time, datetime.datetime):
        time = [time]

    assert shape[0] == len(time)
    assert shape[1] == 1
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()
    assert np.array_equal(data.coords["variable"].values, np.array(["tp06"]))


@pytest.mark.live(timeout=30)
@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("2024-01-01T00:00")]),
    ],
)
@pytest.mark.parametrize("variable", [["z500", "r200"]])
@pytest.mark.parametrize("cache", [True, False])
def test_cds_cache(time, variable, cache):

    ds = CDS_ERA5(cache=cache)
    data = ds(time, variable)
    shape = data.shape

    assert shape[0] == 1
    assert shape[1] == 2
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()
    # Cahce should be present
    assert pathlib.Path(ds.cache).is_dir() == cache

    # Load from cach or refetch
    data = ds(time, variable[0])
    shape = data.shape

    assert shape[0] == 1
    assert shape[1] == 1
    assert shape[2] == 721
    assert shape[3] == 1440
    assert not np.isnan(data.values).any()

    try:
        shutil.rmtree(ds.cache)
    except FileNotFoundError:
        pass


@pytest.mark.live(timeout=5)
@pytest.mark.parametrize(
    "time",
    [
        datetime.datetime(year=1939, month=2, day=25),
        datetime.datetime(year=1, month=1, day=1, hour=13, minute=1),
        datetime.datetime.now(),
    ],
)
@pytest.mark.parametrize("variable", ["mpl"])
def test_cds_available(time, variable):
    with pytest.raises(ValueError):
        ds = CDS_ERA5()
        ds(time, variable)


@patch("earth2studio.data.cds.cdsapi")
def test_cds_lazy_client_init(mock_cdsapi, tmp_path, monkeypatch):
    """Test that cdsapi.Client is created lazily, not during __init__."""
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    ds = CDS_ERA5()
    assert ds._cds_client is None
    mock_cdsapi.Client.assert_not_called()

    # Access the property to trigger lazy init
    _ = ds.cds_client
    mock_cdsapi.Client.assert_called_once()


def test_cds_deprecation_warning():
    """The legacy CDS alias instantiates the ERA5 data source with a warning."""
    with pytest.warns(DeprecationWarning, match="CDS.*will be removed"):
        data_source = CDS()

    assert isinstance(data_source, CDS_ERA5)
    assert isinstance(data_source, CDS)
