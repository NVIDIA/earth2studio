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


_CDS_VALUES = {
    "2m_temperature": 1,
    "10m_u_component_of_wind": 2,
    "geopotential": 3,
    "temperature": 4,
    "total_precipitation": 5,
}


class _FakeCDSClient:
    """CDS client whose jobs complete at once with a GRIB file encoding each field.

    Every message holds ``variable * 1000000 + level * 1000 + day * 24 + hour``,
    so the output tells which message a variable was read from.
    """

    def __init__(
        self, grib_message, refuse_batches=False, queued_updates=0, extra_message=False
    ):
        self.grib_message = grib_message
        self.refuse_batches = refuse_batches
        # Number of status requests answered with "queued" before jobs complete
        self.queued_updates = queued_updates
        # Deliver a field nobody asked for at the end of every GRIB file
        self.extra_message = extra_message
        self.jobs = []

    def retrieve(self, dataset, body):
        from earth2studio.data.cds import CDS_PARAM_IDS

        self.jobs.append((dataset, dict(body)))
        client = self

        def as_list(value):
            return value if isinstance(value, list) else [value]

        class Result:
            final = {"request_id": len(client.jobs), "state": "completed"}

            def update(self):
                if client.queued_updates:
                    client.queued_updates -= 1
                    self.reply = {**self.final, "state": "queued"}
                else:
                    self.reply = self.final

            def download(self, target):
                with open(target, "wb") as file:
                    dates = [
                        (year * 10000 + month * 100, day)
                        for year in as_list(body["year"])
                        for month in as_list(body["month"])
                        for day in as_list(body["day"])
                    ]
                    for name in as_list(body["variable"]):
                        for level in body.get("pressure_level", [None]):
                            for date, day in dates:
                                for time in as_list(body["time"]):
                                    hour = int(time[:2])
                                    value = _CDS_VALUES[name] * 1000000
                                    value += 1000 * int(level or 0) + day * 24 + hour
                                    file.write(
                                        client.grib_message(
                                            value,
                                            edition=1,
                                            level=level,
                                            paramId=CDS_PARAM_IDS[name],
                                            dataDate=date + day,
                                            dataTime=hour * 100,
                                        )
                                    )
                    if client.extra_message:
                        file.write(
                            client.grib_message(
                                0,
                                edition=1,
                                paramId=CDS_PARAM_IDS["land_sea_mask"],
                                dataDate=dates[0][0] + dates[0][1],
                            )
                        )

        if self.refuse_batches and isinstance(body["variable"], list):
            Result.final = {
                "request_id": len(self.jobs),
                "state": "failed",
                "error": {"message": "request too large", "reason": "cost"},
            }
        return Result()


def _batch_source(monkeypatch, tmp_path, grib_message, **kwargs):
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))
    ds = CDS_ERA5(cache=True, verbose=False)
    ds.cds_client = _FakeCDSClient(grib_message, **kwargs)
    return ds, ds.cds_client.jobs


def _field(name, level, time):
    return _CDS_VALUES[name] * 1000000 + 1000 * level + time.day * 24 + time.hour


@pytest.mark.timeout(60)
def test_cds_batched_requests(monkeypatch, tmp_path, grib_message):
    ds, jobs = _batch_source(monkeypatch, tmp_path, grib_message)
    time = [datetime.datetime(2022, 3, 1), datetime.datetime(2022, 3, 2)]
    variable = ["t2m", "u10m", "z500", "z850", "t500"]
    da = ds(time, variable)

    # Three jobs instead of eight: the surface variables, and the pressure
    # level variables grouped by the levels they need, each over both days
    assert len(jobs) == 3
    bodies = {str(body["variable"]): (dataset, body) for dataset, body in jobs}
    dataset, body = bodies["['10m_u_component_of_wind', '2m_temperature']"]
    assert dataset == "reanalysis-era5-single-levels" and "pressure_level" not in body
    assert (body["year"], body["month"], body["day"]) == ([2022], [3], [1, 2])
    assert body["time"] == ["00:00"]
    dataset, body = bodies["['geopotential']"]
    assert dataset == "reanalysis-era5-pressure-levels"
    assert body["pressure_level"] == ["500", "850"]
    assert bodies["['temperature']"][1]["pressure_level"] == ["500"]

    expected = [
        ("t2m", "2m_temperature", 0),
        ("u10m", "10m_u_component_of_wind", 0),
        ("z500", "geopotential", 500),
        ("z850", "geopotential", 850),
        ("t500", "temperature", 500),
    ]
    for name, cds_name, level in expected:
        for i, t in enumerate(time):
            field = da.sel(variable=name).isel(time=i).values
            assert np.all(field == _field(cds_name, level, t)), (name, t)

    # Cached variables are not requested again, new ones only as far as missing
    jobs.clear()
    ds(time, variable)
    assert not jobs
    ds(time, ["t2m", "t850"])
    assert [body["variable"] for _, body in jobs] == [["temperature"]]
    assert jobs[0][1]["pressure_level"] == ["850"]
    assert not list(pathlib.Path(ds.cache).glob("batch_*"))


@pytest.mark.timeout(60)
def test_cds_batched_request_times(monkeypatch, tmp_path, grib_message):
    ds, jobs = _batch_source(monkeypatch, tmp_path, grib_message)
    # A request never asks for more than the fields needed: two days that need
    # different hours are two jobs
    time = [datetime.datetime(2022, 3, 1, 0), datetime.datetime(2022, 3, 2, 12)]
    da = ds(time, "t2m")
    assert sorted((body["day"], body["time"]) for _, body in jobs) == [
        ([1], ["00:00"]),
        ([2], ["12:00"]),
    ]
    for i, t in enumerate(time):
        assert np.all(da.isel(time=i).values == _field("2m_temperature", 0, t))

    # Days with the same hours share a job, also across months and years when
    # the days are the same
    jobs.clear()
    ds([datetime.datetime(2022, 4, day, 6) for day in (1, 2, 3)], "t2m")
    assert [(body["month"], body["day"]) for _, body in jobs] == [([4], [1, 2, 3])]
    jobs.clear()
    ds([datetime.datetime(2021, month, 1) for month in (1, 2, 3)], "t2m")
    assert [(body["year"], body["month"], body["day"]) for _, body in jobs] == [
        ([2021], [1, 2, 3], [1])
    ]
    jobs.clear()
    time = [datetime.datetime(year, 5, 23, 6) for year in (2018, 2019, 2020)]
    da = ds(time, "t2m")
    assert [(body["year"], body["month"], body["day"]) for _, body in jobs] == [
        ([2018, 2019, 2020], [5], [23])
    ]
    assert da.shape[0] == 3 and not np.isnan(da.values).any()

    # Months with different days are separate jobs, large jobs are split by day
    jobs.clear()
    ds.MAX_FIELDS_PER_REQUEST = 2
    time = [datetime.datetime(2022, 5, day) for day in (1, 2, 3)]
    ds(time + [datetime.datetime(2022, 6, 1)], "t2m")
    assert sorted((body["month"], body["day"]) for _, body in jobs) == [
        ([5], [1, 2]),
        ([5], [3]),
        ([6], [1]),
    ]
    # and by year and month before that, as many of them per job as fit
    jobs.clear()
    ds([datetime.datetime(year, 7, 1) for year in (2018, 2019, 2020)], "t2m")
    assert sorted(body["year"] for _, body in jobs) == [[2018, 2019], [2020]]
    # then by month
    jobs.clear()
    ds([datetime.datetime(2017, m, day) for m in (1, 2) for day in (1, 2)], "t2m")
    assert sorted((body["month"], body["day"]) for _, body in jobs) == [
        ([1], [1, 2]),
        ([2], [1, 2]),
    ]
    # A single day above the limit is split by hour, a single hour is kept whole
    jobs.clear()
    ds([datetime.datetime(2016, 1, 1, hour) for hour in (0, 6, 12)], ["t2m", "u10m"])
    assert sorted(body["time"] for _, body in jobs) == [["00:00"], ["06:00"], ["12:00"]]
    assert all(len(body["variable"]) == 2 for _, body in jobs)


@pytest.mark.timeout(60)
def test_cds_batched_requests_wait_in_queue(monkeypatch, tmp_path, grib_message):
    # All requests are queued before the first one is waited for, and polled
    # until each has completed. Fields nobody asked for are ignored.
    ds, jobs = _batch_source(
        monkeypatch, tmp_path, grib_message, queued_updates=3, extra_message=True
    )
    waits = []
    monkeypatch.setattr("earth2studio.data.cds.sleep", waits.append)
    time = datetime.datetime(2022, 3, 1)
    da = ds(time, ["t2m", "z500"])
    assert len(jobs) == 2 and waits == [2.0, 2.0]
    assert np.all(da.sel(variable="t2m").values == _field("2m_temperature", 0, time))
    assert np.all(da.sel(variable="z500").values == _field("geopotential", 500, time))


@pytest.mark.timeout(60)
def test_cds_batched_request_falls_back(monkeypatch, tmp_path, grib_message):
    # A refused batch leaves the per variable requests to fetch the data
    ds, jobs = _batch_source(monkeypatch, tmp_path, grib_message, refuse_batches=True)
    time = datetime.datetime(2022, 3, 1)
    da = ds(time, ["t2m", "z500"])
    assert np.all(da.sel(variable="t2m").values == _field("2m_temperature", 0, time))
    assert np.all(da.sel(variable="z500").values == _field("geopotential", 500, time))
    single = [body["variable"] for _, body in jobs if isinstance(body["variable"], str)]
    assert sorted(single) == ["2m_temperature", "geopotential"]
    assert not list(pathlib.Path(ds.cache).glob("batch_*"))


@pytest.mark.timeout(60)
def test_cds_batched_tp06_fields(monkeypatch, tmp_path, grib_message):
    # tp06 is summed from six hourly fields, fetched here with one job
    ds, jobs = _batch_source(monkeypatch, tmp_path, grib_message)
    pathlib.Path(ds.cache).mkdir(parents=True, exist_ok=True)
    time = datetime.datetime(2022, 3, 2, 3)
    ds._prefetch([time], ["tp06"])
    assert sorted((body["variable"], body["day"]) for _, body in jobs) == [
        (["total_precipitation"], [1]),
        (["total_precipitation"], [2]),
    ]
    for hours in range(6):
        t = time - datetime.timedelta(hours=hours)
        path = ds._cache_path(
            t, "reanalysis-era5-single-levels", "total_precipitation", [""]
        )
        assert pathlib.Path(path).is_file()


def test_cds_param_ids_cover_lexicon():
    from earth2studio.data.cds import CDS_PARAM_IDS
    from earth2studio.lexicon import CDS_ERA5Lexicon

    batched = ("reanalysis-era5-single-levels", "reanalysis-era5-pressure-levels")
    names = {
        name
        for dataset, name, _ in (
            value.split("::") for value in CDS_ERA5Lexicon.VOCAB.values()
        )
        if dataset in batched
    }
    # tp06 is derived from total_precipitation rather than requested
    assert names - set(CDS_PARAM_IDS) == {"total_precipitation_06"}


def test_cds_cross_product_blocks():
    from itertools import product

    from earth2studio.data.cds import _cross_product_blocks

    def times_of(blocks):
        return [
            datetime.datetime(*parts) for block in blocks for parts in product(*block)
        ]

    # Same hours on several days, months and years merge into one block
    full = [
        datetime.datetime(year, month, day, hour)
        for year in (2020, 2021)
        for month in (1, 2)
        for day in (1, 15)
        for hour in (0, 12)
    ]
    assert _cross_product_blocks(full) == [([2020, 2021], [1, 2], [1, 15], [0, 12])]
    # Times that do not form a cross product stay apart
    ragged = [
        datetime.datetime(2020, 1, 1, 0),
        datetime.datetime(2020, 1, 1, 6),
        datetime.datetime(2020, 1, 2, 0),
        datetime.datetime(2020, 2, 1, 0),
        datetime.datetime(2021, 1, 31, 18),
    ]
    blocks = _cross_product_blocks(ragged + ragged[:1])
    assert blocks == [
        ([2020], [1], [1], [0, 6]),
        ([2020], [1], [2], [0]),
        ([2020], [2], [1], [0]),
        ([2021], [1], [31], [18]),
    ]
    # Every time lies in exactly one block, and no block asks for more
    assert sorted(times_of(blocks)) == sorted(ragged)
    assert _cross_product_blocks([]) == []
