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

"""Shared fixtures for data source tests. Tox supervises process cleanup."""

from __future__ import annotations

import logging
import re
from datetime import datetime

import numpy as np
import pytest
from loguru import logger


@pytest.fixture
def mock_statistic_grib(monkeypatch, tmp_path):
    """Tiny GRIB fields whose values encode valid time; retain real record lookup."""
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    def install(ds, missing=()):
        calls = []
        name = type(ds).__module__.rsplit(".", 1)[-1]
        for axis in ("GFS_LAT", "GFS_LON") if name == "gfs" else ("HRRR_Y", "HRRR_X"):
            monkeypatch.setattr(ds, axis, np.arange(2))

        def hours(uri):
            day = re.search(r"(?:gfs|hrrr)\.(\d{8})", uri)[1]
            cycle = int(re.search(r"\.t(\d{2})z", uri)[1])
            lead = int(re.search(r"f(\d+)(?:\.|$)", uri)[1])
            return (
                datetime.strptime(day, "%Y%m%d") - datetime(2024, 1, 1)
            ).total_seconds() / 3600 + cycle + lead, lead

        async def index(uri):
            calls.append(uri)
            value, lead = hours(uri)
            step = "anl" if lead == 0 else f"{lead} hour fcst"
            if value in missing:
                return {}
            records = {
                f"1::TMP::2 m above ground::{step}": (0, 1),
                f"2::HGT::500 mb::{step}": (1, 1),
            }
            if name == "gfs" and lead:
                start = 6 * ((lead - 1) // 6)
                records[f"3::APCP::surface::{start}-{lead} hour acc fcst"] = (2, 1)
            return records

        async def remote(uri, byte_offset=0, byte_length=None):
            return uri, byte_offset

        def decode(record):
            uri, offset = record
            value, lead = hours(uri)
            if offset == 2:
                start = 6 * ((lead - 1) // 6)
                # Hourly rainfall increases with lead, in kg/m2; buckets reset at 6h.
                return np.full((2, 2), (lead * (lead + 1) - start * (start + 1)) / 2)
            return np.array([[value, np.nan if value % 2 else value], [np.nan, value]])

        monkeypatch.setattr(ds, "_fetch_index", index)
        monkeypatch.setattr(ds, "_fetch_remote_file", remote)
        # The records above are not real byte ranges, keep them off the network
        monkeypatch.setattr(ds, "_prefetch_remote_ranges", lambda *a, **k: [])
        monkeypatch.setattr(f"earth2studio.data.{name}.decode_grib_message", decode)
        return calls

    return install


class FakeGribStore:
    """In-memory obspec store of GRIB files that share one index.

    Every byte of a GRIB file holds the number of the 100 byte record it lies
    in, so a decoded cache file tells which byte range it was cut from.
    """

    RECORD = 100

    def __init__(self, index_lines, fail_merged=False):
        self.index = "\n".join(index_lines).encode()
        self.fail_merged = fail_merged
        self.index_gets = []
        self.ranges = []

    async def get_async(self, key):
        self.index_gets.append(key)
        index = self.index

        class Result:
            async def buffer_async(self):
                return index

        return Result()

    async def get_range_async(self, key, *, start, end=None, length=None):
        end = start + length if end is None else end
        self.ranges.append((key, start, end))
        if self.fail_merged and end - start > self.RECORD:
            raise ConnectionError("merged request refused")
        records = np.arange(start, end) // self.RECORD % 251
        return records.astype(np.uint8).tobytes()

    def requests(self):
        """Requested byte ranges without the object key, sorted"""
        return sorted((start, end) for _, start, end in self.ranges)


@pytest.fixture
def fake_grib_store(monkeypatch, tmp_path):
    """Serve a GRIB source from a :class:`FakeGribStore`, decoding record numbers."""
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    def install(ds, index_lines, fail_merged=False):
        store = FakeGribStore(index_lines, fail_merged=fail_merged)
        ds.store = store
        name = type(ds).__module__.rsplit(".", 1)[-1]

        def decode(grib_file, message_index=1):
            with open(grib_file, "rb") as file:
                data = file.read()
            # One whole record per cache file, never a merged request
            assert len(data) == FakeGribStore.RECORD and len(set(data)) == 1
            return np.array(float(data[0] + 1000 * (message_index - 1)))

        monkeypatch.setattr(f"earth2studio.data.{name}.decode_grib_message", decode)
        return store

    return install


@pytest.fixture
def grib_message():
    """Build constant GRIB messages on the 0.25 degree global grid with eccodes."""
    eccodes = pytest.importorskip("eccodes")
    grid = {
        "Ni": 1440,
        "Nj": 721,
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfLastGridPointInDegrees": 359.75,
        "iDirectionIncrementInDegrees": 0.25,
        "jDirectionIncrementInDegrees": 0.25,
    }

    def build(value, edition=2, level=None, **keys):
        kind = "sfc" if level is None else "pl"
        handle = eccodes.codes_grib_new_from_samples(f"regular_ll_{kind}_grib{edition}")
        try:
            for key, key_value in {**grid, **keys}.items():
                eccodes.codes_set(handle, key, key_value)
            if level is not None:
                eccodes.codes_set(handle, "level", int(level))
            eccodes.codes_set_values(handle, np.full(1440 * 721, float(value)))
            return eccodes.codes_get_message(handle)
        finally:
            eccodes.codes_release(handle)

    return build


@pytest.fixture
def mock_statistic_zarr(monkeypatch, tmp_path):
    """Small surface Zarr fields, shared by ERA5 statistics tests."""
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))

    def install(ds):
        reads = []

        class Array:
            def __init__(self, levels):
                self.levels = levels
                self.shape = (10**6,) + (37,) * levels + (2, 2)

            async def getitem(self, index):
                if isinstance(index, slice):  # trailing-sum variables read a range
                    hours = range(index.start, index.stop)
                    reads.extend(hours)
                    return np.stack([np.full((2, 2), float(h)) for h in hours])
                if isinstance(index, tuple):  # single (time, level) field
                    reads.append(int(index[0]))
                    return np.full((2, 2), float(index[0] + index[1]))
                reads.append(int(index))
                # Pressure-level chunks hold every level of an hour; level k is +k
                field = np.full((2, 2), float(index))
                return field + np.arange(37)[:, None, None] if self.levels else field

        class Group:
            async def get(self, name):
                return Array(levels=int(name == "temperature"))

        prefix = "ARCO" if type(ds).__name__ == "ARCO_ERA5" else "WB2_ERA5"
        for axis in ("LAT", "LON"):
            monkeypatch.setattr(ds, f"{prefix}_{axis}", np.arange(2))
        ds.zarr_group = ds.ml_zarr_group = Group()
        ds.level_coords = ds.ml_level_coords = np.r_[500, 850, 851:886]
        return reads

    return install


@pytest.fixture
def caplog(caplog):
    """Extend caplog to also capture loguru log records."""
    handler_id = logger.add(caplog.handler, format="{message}", level=0)
    with caplog.at_level(logging.DEBUG):
        yield caplog
    logger.remove(handler_id)
