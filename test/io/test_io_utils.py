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

import numpy as np
import pytest
import xarray as xr

from earth2studio.grids import E2S_CRS, LatLonGrid
from earth2studio.io.utils import (
    TIME_UNIT_ENV,
    output_template,
    plan_arrays,
    plan_read,
    plan_write,
    time_unit,
)
from earth2studio.models.px import Persistence
from earth2studio.utils.coords import (
    E2S_DYNAMIC_DIMS,
    E2S_STATISTICS,
    coord_array,
)

GRID = LatLonGrid(np.array([1.0, 0.0, -1.0]), np.arange(4.0))
TIMES = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[s]")
LEADS = np.arange(3) * np.timedelta64(6, "h")


@pytest.fixture
def signature() -> xr.DataArray:
    model = Persistence(["t2m", "tp:sum:6h"], GRID)
    return model.output_coords(model.input_coords())


def test_output_template(signature: xr.DataArray) -> None:
    assert signature.attrs[E2S_DYNAMIC_DIMS] == ("batch",)
    template = output_template(
        signature, {"ensemble": [0, 1], "time": TIMES}, {"lead_time": LEADS}
    )
    assert template.dims == ("ensemble", "time", "lead_time", "variable", "lat", "lon")
    assert dict(template.sizes) == {
        "ensemble": 2,
        "time": 2,
        "lead_time": 3,
        "variable": 2,
        "lat": 3,
        "lon": 4,
    }
    assert template.attrs[E2S_DYNAMIC_DIMS] == ()
    assert template.attrs[E2S_CRS] == signature.attrs[E2S_CRS]
    assert set(template.attrs[E2S_STATISTICS]) == {"tp:sum:6h"}
    np.testing.assert_array_equal(template.lat, GRID.coords()["lat"])
    with pytest.raises(TypeError, match="field values"):
        template.values  # allocation-free


def test_output_template_without_dynamic_dims() -> None:
    concrete = coord_array(("variable",), {"variable": ["t2m"]})
    template = output_template(concrete, {"time": TIMES})
    assert template.dims == ("time", "variable")


def test_output_template_rejects(signature: xr.DataArray) -> None:
    with pytest.raises(ValueError, match="already fixed"):
        output_template(signature, {"lead_time": LEADS})
    with pytest.raises(ValueError, match="unknown"):
        output_template(signature, {"time": TIMES}, {"level": [500]})
    with pytest.raises(ValueError, match="spatial"):
        output_template(signature, {"time": TIMES}, {"lat": [0.0]})
    with pytest.raises(ValueError, match="nonempty"):
        output_template(signature, {"time": TIMES[:0]})


def test_plan_arrays(signature: xr.DataArray) -> None:
    template = output_template(signature, {"time": TIMES}, {"lead_time": LEADS})
    plan = plan_arrays(template)
    assert plan.names == ("t2m", "tp:sum:6h")
    assert plan.dims == ("time", "lead_time", "lat", "lon")
    assert plan.shape == (2, 3, 3, 4)
    assert "variable" not in plan.coords
    assert plan.coords["time"].dtype == np.dtype("datetime64[ns]")
    assert plan.dtype == np.float32
    assert np.isnan(plan.fill_value)
    assert E2S_STATISTICS not in plan.attrs
    assert E2S_DYNAMIC_DIMS not in plan.attrs
    assert plan.attrs[E2S_CRS] == signature.attrs[E2S_CRS]


def test_time_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TIME_UNIT_ENV, raising=False)
    assert time_unit() == "ns"
    monkeypatch.setenv(TIME_UNIT_ENV, "us")
    assert time_unit() == "us"
    monkeypatch.setenv(TIME_UNIT_ENV, "D")
    with pytest.raises(ValueError, match=TIME_UNIT_ENV):
        time_unit()


@pytest.mark.parametrize("unit", ["us", "ms", "s"])
def test_plan_arrays_out_of_range_times(
    monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    # Climate years nanoseconds cannot hold are stored in the configured unit
    monkeypatch.setenv(TIME_UNIT_ENV, unit)
    times = np.array(["0311-01-01", "2311-07-01"], dtype="datetime64[s]")
    leads = np.array([0, 400 * 365], dtype="timedelta64[D]")
    template = coord_array(
        ("time", "lead_time"), {"time": times, "lead_time": leads}, name="a"
    )
    plan = plan_arrays(template)
    assert plan.coords["time"].dtype == np.dtype(f"datetime64[{unit}]")
    assert plan.coords["lead_time"].dtype == np.dtype(f"timedelta64[{unit}]")
    np.testing.assert_array_equal(plan.coords["time"].values, times)
    np.testing.assert_array_equal(plan.coords["lead_time"].values, leads)


def test_plan_arrays_time_unit_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Labels the unit cannot hold raise instead of wrapping or truncating
    monkeypatch.setenv(TIME_UNIT_ENV, "ns")
    climate = np.array(["0311-01-01"], dtype="datetime64[s]")
    with pytest.raises(ValueError, match="'time' label 0311-01-01.*overflow"):
        plan_arrays(coord_array(("time",), {"time": climate}, name="a"))
    leads = np.array([400 * 365], dtype="timedelta64[D]")
    with pytest.raises(ValueError, match="'lead_time'.*overflow"):
        plan_arrays(coord_array(("lead_time",), {"lead_time": leads}, name="a"))

    monkeypatch.setenv(TIME_UNIT_ENV, "us")
    fine = np.array(["2024-01-01T00:00:00.000001500"], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="losing precision"):
        plan_arrays(coord_array(("time",), {"time": fine}, name="a"))


def test_plan_arrays_keeps_stored_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Coordinates already in a store keep their unit, whatever the setting says
    monkeypatch.setenv(TIME_UNIT_ENV, "ns")
    template = coord_array(("time", "lat"), {"time": TIMES, "lat": [0.0]}, name="a")
    existing = {"time": xr.Variable("time", TIMES.astype("datetime64[us]"))}
    plan = plan_arrays(template, existing)
    assert list(plan.coords) == ["lat"]
    with pytest.raises(ValueError, match="time"):
        plan_arrays(template, {"time": xr.Variable("time", TIMES[::-1])})


def test_plan_arrays_new_coords_in_stored_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Time coordinates new to a store take the unit of the ones it already has,
    # the coarsest if they differ, whatever the setting says
    monkeypatch.setenv(TIME_UNIT_ENV, "ns")
    times = np.array(["0311-01-01", "2311-07-01"], dtype="datetime64[s]")
    leads = np.array([0, 6], dtype="timedelta64[h]")
    valid_time = times[:, None] + leads
    template = coord_array(
        ("time", "lead_time"),
        {
            "time": times,
            "lead_time": leads,
            "valid_time": (("time", "lead_time"), valid_time),
        },
        name="a",
    )
    existing = {"time": xr.Variable("time", times.astype("datetime64[us]"))}
    plan = plan_arrays(template, existing)
    assert list(plan.coords) == ["lead_time", "valid_time"]
    assert plan.coords["lead_time"].dtype == np.dtype("timedelta64[us]")
    assert plan.coords["valid_time"].dtype == np.dtype("datetime64[us]")
    np.testing.assert_array_equal(plan.coords["valid_time"].values, valid_time)

    existing["lead_time"] = xr.Variable("lead_time", leads.astype("timedelta64[ms]"))
    plan = plan_arrays(template, existing)
    assert plan.coords["valid_time"].dtype == np.dtype("datetime64[ms]")


def test_plan_arrays_existing_coords() -> None:
    template = coord_array(("lat", "lon"), {"lat": [0.0, np.nan], "lon": [1]}, name="a")
    existing = {"lat": xr.Variable("lat", [0.0, np.nan])}
    assert list(plan_arrays(template, existing).coords) == ["lon"]
    with pytest.raises(ValueError, match="lat"):
        plan_arrays(template, {"lat": xr.Variable("lat", [0.0, 1.0])})


def test_plan_arrays_rejects() -> None:
    with pytest.raises(ValueError, match="collide"):
        plan_arrays(coord_array(("sample",), {"sample": [0, 1]}, name="sample"))
    with pytest.raises(ValueError, match="collide"):
        plan_arrays(
            coord_array(("x",), {"x": [0]}, name="lat"),
            {"lat": xr.Variable("lat", [0.0])},
        )
    repeated = np.array(["2024-01-01"] * 2, dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="unique"):
        plan_arrays(coord_array(("time",), {"time": repeated}, name="a"))


def test_plan_write_indexers() -> None:
    arrays = {"t2m": {"time": 2, "lat": 3}}
    coords = {"time": TIMES.astype("datetime64[ns]"), "lat": np.array([1.0, 0.0, -1.0])}

    contiguous = xr.DataArray(
        np.zeros((1, 1, 2)),
        dims=("time", "variable", "lat"),
        coords={"time": TIMES[1:], "variable": ["t2m"], "lat": [0.0, -1.0]},
    )
    [(name, indexers, field)] = plan_write(contiguous, arrays, coords)
    assert name == "t2m"
    assert indexers == {"time": slice(1, 2), "lat": slice(1, 3)}
    assert field.dims == ("time", "lat")

    gapped = xr.DataArray(
        np.arange(2.0).reshape(1, 2),
        dims=("time", "lat"),
        coords={"time": TIMES[:1], "lat": [-1.0, 1.0]},
        name="t2m",
    )
    [(_, indexers, field)] = plan_write(gapped, arrays, coords)
    np.testing.assert_array_equal(indexers["lat"], [0, 2])
    np.testing.assert_array_equal(field.lat, [1.0, -1.0])
    np.testing.assert_array_equal(field.values, [[1.0, 0.0]])


def test_plan_write_unlabelled_dimensions() -> None:
    arrays = {"t2m": {"sample": 3}}
    full = xr.DataArray(np.zeros(3), dims="sample", name="t2m")
    [(_, indexers, _)] = plan_write(full, arrays, {})
    assert indexers == {"sample": slice(None)}
    with pytest.raises(ValueError, match="no labels"):
        plan_write(full.assign_coords(sample=[0, 1, 2]), arrays, {})
    with pytest.raises(ValueError, match="span all 3"):
        plan_write(full.isel(sample=[0]), arrays, {})
    with pytest.raises(ValueError, match="span all 3"):
        plan_write(full.isel(sample=[0]), arrays, {"sample": np.arange(3)})


def test_plan_read() -> None:
    arrays = {"t2m": {"time": 2, "lat": 3}, "u10m": {"time": 2, "lat": 3}}
    coords = {"time": TIMES.astype("datetime64[ns]"), "lat": np.array([1.0, 0.0, -1.0])}
    selection = {"lat": [-1.0, 1.0], "variable": ["u10m"], "time": TIMES}
    selection, names, indexers = plan_read(selection, arrays, coords)
    assert selection.dims == ("lat", "variable", "time")
    assert names == ("u10m",)
    assert indexers["time"] == slice(0, 2)
    np.testing.assert_array_equal(indexers["lat"], [2, 0])  # requested order
    with pytest.raises(ValueError, match="differ"):
        plan_read({"variable": ["t2m"], "lat": [0.0]}, arrays, coords)


def test_plan_read_in_stored_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Labels are looked up in the unit the store recorded, not the setting
    monkeypatch.setenv(TIME_UNIT_ENV, "ns")
    arrays = {"t2m": {"time": 2}}
    times = np.array(["0311-01-01", "2311-07-01"], dtype="datetime64[s]")
    coords = {"time": times.astype("datetime64[us]")}
    selection = {"variable": ["t2m"], "time": times[::-1]}
    _, _, indexers = plan_read(selection, arrays, coords)
    np.testing.assert_array_equal(indexers["time"], [1, 0])
    fine = np.array(["2024-01-01T00:00:00.000000001"], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="losing precision"):
        plan_read({"variable": ["t2m"], "time": fine}, arrays, coords)
