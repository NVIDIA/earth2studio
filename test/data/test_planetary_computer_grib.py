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


"""Offline checks for request-scoped Planetary Computer GRIB index ownership."""

import asyncio
from datetime import datetime
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from earth2studio.data import planetary_computer as pc

TIME = datetime(2025, 1, 1, 18)
VALUES = np.arange(8, dtype=np.float64).reshape(2, 4)


@pytest.fixture
def local_ifs(monkeypatch, tmp_path):
    """Exercise the actual request/planning/extraction path without remote assets."""
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(
        pc.PlanetaryComputerECMWFOpenDataIFS, "LATITUDE", np.array([1, 0])
    )
    monkeypatch.setattr(
        pc.PlanetaryComputerECMWFOpenDataIFS, "LONGITUDE", np.arange(4) * 90
    )
    source = pc.PlanetaryComputerECMWFOpenDataIFS(verbose=False)
    asset = tmp_path / "input.grib2"
    asset.touch()
    item = SimpleNamespace(
        id="local-ifs",
        assets={
            "data": SimpleNamespace(
                href="https://test.blob.core.windows.net/ecmwf/input.grib2",
                media_type="application/x-grib",
            )
        },
    )
    monkeypatch.setattr(source, "_locate_item", lambda when: item)
    monkeypatch.setattr(source, "_local_asset_path", lambda *args: asset)
    state = SimpleNamespace(
        created=[], selections=[], failure=None, offset=0, native_index=pc.pygrib.index
    )

    class Message:
        @property
        def values(self):
            if state.failure == "decode":
                raise ValueError("decode failed")
            if state.failure == "assignment":
                return np.zeros((3, 5))
            return VALUES + state.offset

    class Index:
        def __init__(self, path, *keys):
            if state.failure == "open" and len(keys) > 1:
                raise OSError("index open failed")
            self.path, self.keys, self.closed = path, keys, 0
            state.created.append(self)

        def select(self, **selection):
            assert self.closed == 0
            state.selections.append((self.path, selection))
            if state.failure == "select":
                raise ValueError("selection failed")
            if state.failure == "missing":
                return []
            if state.failure == "multiple":
                return [Message(), Message()]
            return [Message()]

        def close(self):
            self.closed += 1

    monkeypatch.setattr(pc.pygrib, "index", Index)
    return source, asset, state


def test_ifs_reuses_exact_key_signatures_and_preserves_values(local_ifs):
    source, _, state = local_ifs
    names = ["t2m", "z500", "u10m", "t500", "t2m"]
    data = source(TIME, names)
    assert data.dims == ("time", "variable", "lat", "lon")
    assert data.dtype == np.float64
    assert data.coords["variable"].values.tolist() == names
    expected = np.roll(VALUES, -2, -1)
    np.testing.assert_array_equal(data.values[0, 0], expected)
    np.testing.assert_array_equal(data.values[0, 2], expected)
    np.testing.assert_array_equal(data.values[0, 4], expected)
    # The geopotential-height modifier must still be applied after decoding.
    np.testing.assert_array_equal(data.values[0, 1], expected * 9.81)
    assert [index.keys for index in state.created] == [
        ("shortName",),
        ("shortName", "typeOfLevel", "level"),
    ]
    assert all(index.closed == 1 for index in state.created)
    assert state.selections[1][1] == {
        "shortName": "gh",
        "typeOfLevel": "isobaricInhPa",
        "level": 500.0,
    }


def test_ifs_new_request_reopens_indexes(local_ifs):
    source, _, state = local_ifs
    before = source(TIME, ["t2m", "u10m", "t500"])
    state.offset = 100
    after = source(TIME, ["t2m", "u10m", "t500"])
    np.testing.assert_array_equal(after.values, before.values + 100)
    assert len(state.created) == 4
    assert all(index.closed == 1 for index in state.created)


def test_ifs_direct_extraction_retains_per_call_ownership(local_ifs):
    source, asset, state = local_ifs
    plan = SimpleNamespace(local_path=asset)
    spec = pc.VariableSpec(0, "t2m", "2t::::", lambda array: array)
    first = source.extract_variable_numpy(plan, spec, TIME)
    second = source.extract_variable_numpy(plan, spec, TIME)
    np.testing.assert_array_equal(first, second)
    assert len(state.created) == 2
    assert all(index.closed == 1 for index in state.created)


@pytest.mark.parametrize(
    "failure, error, message",
    [
        ("open", OSError, "index open failed"),
        ("select", ValueError, "selection failed"),
        ("missing", IndexError, "list index out of range"),
        ("multiple", Exception, "Selection contains more than one GRIB element"),
        ("decode", ValueError, "decode failed"),
        ("assignment", ValueError, None),
    ],
)
def test_ifs_closes_indexes_on_failure_and_recovers(local_ifs, failure, error, message):
    source, _, state = local_ifs
    state.failure = failure
    with pytest.raises(error, match=message):
        source(TIME, ["t2m", "t500"])
    assert state.created
    assert all(index.closed == 1 for index in state.created)
    state.failure = None
    source(TIME, ["t2m", "t500"])
    assert all(index.closed == 1 for index in state.created)


def test_ifs_modifier_failure_closes_all_indexes(local_ifs):
    source, _, state = local_ifs

    def fail(array):
        raise RuntimeError("modifier failed")

    source._lexicon = {
        "t2m": ("2t::::", lambda array: array),
        "z500": ("gh::500::", fail),
    }
    with pytest.raises(RuntimeError, match="modifier failed"):
        source(TIME, ["t2m", "z500"])
    assert len(state.created) == 2
    assert all(index.closed == 1 for index in state.created)


def test_ifs_concurrent_fetches_own_separate_indexes(local_ifs, monkeypatch):
    source, _, state = local_ifs
    locate = source._locate_item
    barrier = Barrier(2)

    def overlapping_lookup(when):
        barrier.wait(timeout=5)
        return locate(when)

    monkeypatch.setattr(source, "_locate_item", overlapping_lookup)

    async def fetch_both():
        return await asyncio.gather(
            source.fetch(TIME, ["t2m", "u10m", "t500"]),
            source.fetch(TIME, ["t2m", "u10m", "t500"]),
        )

    first, second = asyncio.run(fetch_both())
    xr.testing.assert_identical(first, second)
    assert len(state.created) == 4
    assert all(index.closed == 1 for index in state.created)


def test_ifs_distinct_assets_do_not_share_indexes(local_ifs, monkeypatch, tmp_path):
    source, asset, state = local_ifs
    second = tmp_path / "second.grib2"
    second.touch()
    prepare = source._prepare_asset_plans

    def plans(item, variables):
        first = prepare(item, variables[:1])[0]
        other = prepare(item, variables[1:])[0]
        other.local_path = second
        return [first, other]

    monkeypatch.setattr(source, "_prepare_asset_plans", plans)
    source(TIME, ["t2m", "u10m"])
    assert {index.path for index in state.created} == {str(asset), str(second)}
    assert len(state.created) == 2
    assert all(index.closed == 1 for index in state.created)


def test_ifs_cancellation_closes_indexes(local_ifs):
    source, _, state = local_ifs

    def cancelled(array):
        raise asyncio.CancelledError

    source._lexicon = {
        "t2m": ("2t::::", lambda array: array),
        "z500": ("gh::500::", cancelled),
    }
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(source.fetch(TIME, ["t2m", "z500"]))
    assert len(state.created) == 2
    assert all(index.closed == 1 for index in state.created)


@pytest.mark.parametrize("override", ["instance", "subclass"])
def test_ifs_preserves_custom_extraction_overrides(local_ifs, monkeypatch, override):
    source, _, state = local_ifs
    calls = []
    default = source.extract_variable_numpy

    def custom(plan, spec, when):
        calls.append(spec.variable_id)
        return default(plan, spec, when) + 1

    if override == "instance":
        monkeypatch.setattr(source, "extract_variable_numpy", custom)
    else:

        class CustomIFS(pc.PlanetaryComputerECMWFOpenDataIFS):
            def extract_variable_numpy(self, plan, spec, target_time):
                return custom(plan, spec, target_time)

        other = CustomIFS(verbose=False)
        monkeypatch.setattr(other, "_locate_item", source._locate_item)
        monkeypatch.setattr(other, "_local_asset_path", source._local_asset_path)
        source = other
    names = ["t2m", "u10m", "t500"]
    output = source(TIME, names)
    assert calls == names
    np.testing.assert_array_equal(output.values[0, 0], np.roll(VALUES, -2, -1) + 1)
    assert len(state.created) == len(names)
    assert all(index.closed == 1 for index in state.created)


def test_ifs_index_reuse_with_native_grib_messages(local_ifs, monkeypatch):
    eccodes = pytest.importorskip("eccodes")
    source, asset, state = local_ifs
    names = ["t2m", "u10m", "z500", "t850", "t2m"]
    with asset.open("wb") as stream:
        for number, (short, level) in enumerate(
            (("2t", 2), ("10u", 10), ("gh", 500), ("t", 850))
        ):
            pressure = number >= 2
            message = eccodes.codes_grib_new_from_samples(
                "regular_ll_pl_grib2" if pressure else "regular_ll_sfc_grib2"
            )
            try:
                for key, value in {
                    "Ni": 4,
                    "Nj": 2,
                    "latitudeOfFirstGridPointInDegrees": 1,
                    "latitudeOfLastGridPointInDegrees": 0,
                    "longitudeOfFirstGridPointInDegrees": 0,
                    "longitudeOfLastGridPointInDegrees": 270,
                    "iDirectionIncrementInDegrees": 90,
                    "jDirectionIncrementInDegrees": 1,
                    "typeOfLevel": "isobaricInhPa" if pressure else "heightAboveGround",
                    "level": level,
                    "shortName": short,
                }.items():
                    eccodes.codes_set(message, key, value)
                eccodes.codes_set_values(message, VALUES.ravel() + number * 10)
                eccodes.codes_write(message, stream)
            finally:
                eccodes.codes_release(message)
    created = []

    def native_index(path, *keys):
        created.append(keys)
        return state.native_index(path, *keys)

    monkeypatch.setattr(pc.pygrib, "index", native_index)
    plan = SimpleNamespace(local_path=asset)
    expected = []
    for number, name in enumerate(names):
        key, modifier = source._lexicon[name]
        spec = pc.VariableSpec(number, name, key, modifier)
        expected.append(source.extract_variable_numpy(plan, spec, TIME))
    assert len(created) == len(names)
    created.clear()
    actual = source(TIME, names)
    np.testing.assert_array_equal(actual.values[0], np.stack(expected))
    assert created == [("shortName",), ("shortName", "typeOfLevel", "level")]
