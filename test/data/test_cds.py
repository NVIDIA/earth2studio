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


@pytest.mark.live(timeout=120)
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


@pytest.mark.live(timeout=90)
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


@pytest.mark.live(timeout=30)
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


class _FakeModelLevelReply:
    """Completed CDS request that writes a model level GRIB file on download."""

    def __init__(self, body, fields):
        self.reply = {"request_id": "fake", "state": "completed"}
        self._body = body
        self._fields = fields

    def update(self):
        pass

    def download(self, target):
        import eccodes

        model_levels = "levelist" in self._body
        levels = (
            self._body["levelist"].split("/")
            if model_levels
            else self._body["pressure_level"]
        )
        with open(target, "wb") as file:
            for level in levels:
                gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
                for key, value in {
                    "Ni": 1440,
                    "Nj": 721,
                    "latitudeOfFirstGridPointInDegrees": 90.0,
                    "latitudeOfLastGridPointInDegrees": -90.0,
                    "longitudeOfFirstGridPointInDegrees": 0.0,
                    "longitudeOfLastGridPointInDegrees": 359.75,
                    "iDirectionIncrementInDegrees": 0.25,
                    "jDirectionIncrementInDegrees": 0.25,
                    "typeOfLevel": "hybrid" if model_levels else "isobaricInhPa",
                    "level": int(level),
                    "paramId": int(self._body["param"]) if model_levels else 131,
                    "bitsPerValue": 24,
                }.items():
                    eccodes.codes_set(gid, key, value)
                eccodes.codes_set_values(gid, self._fields[int(level)].ravel())
                eccodes.codes_write(gid, file)
                eccodes.codes_release(gid)


class _FakeModelLevelClient:
    def __init__(self, fields):
        self.requests = []
        self._fields = fields

    def retrieve(self, dataset, body):
        self.requests.append((dataset, body))
        return _FakeModelLevelReply(body, self._fields)


@pytest.mark.parametrize("variable", [["t137k"], ["t137k", "u500", "t100k"]])
def test_cds_model_levels(variable, tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))
    rng = np.random.default_rng(0)
    fields = {level: rng.random((721, 1440)) + level for level in (500, 100, 137)}
    ds = CDS_ERA5(cache=True, verbose=False)
    ds.cds_client = _FakeModelLevelClient(fields)
    time = datetime.datetime(year=2021, month=7, day=10, hour=6)

    data = ds(time, variable)

    assert data.shape == (1, len(variable), 721, 1440)
    assert np.array_equal(data.coords["variable"].values, np.array(variable))
    for i, name in enumerate(variable):
        level = int(name[1:].removesuffix("k"))
        assert np.allclose(data.values[0, i], fields[level], atol=1e-3)
    # One request per parameter with all of its levels
    requests = ds.cds_client.requests
    assert [dataset for dataset, _ in requests] == (
        ["reanalysis-era5-complete", "reanalysis-era5-pressure-levels"]
        if "u500" in variable
        else ["reanalysis-era5-complete"]
    )
    body = requests[0][1]
    assert body == {
        "class": "ea",
        "expver": "1",
        "stream": "oper",
        "type": "an",
        "levtype": "ml",
        "param": "130",
        "levelist": "/".join(n[1:-1] for n in variable if n.startswith("t")),
        "date": "2021-07-10",
        "time": "06:00:00",
        "grid": "0.25/0.25",
    }
    # Served from the cache on the second call
    request_count = len(requests)
    ds(time, variable)
    assert len(ds.cds_client.requests) == request_count
