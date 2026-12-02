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
import torch
import xarray as xr

from earth2studio.data import RegriddedSource, fetch_data
from earth2studio.grids import (
    E2S_CRS,
    E2S_GRID_ID,
    BilinearRegridder,
    CurvilinearGrid,
    LatLonGrid,
    NearestRegridder,
    PointGrid,
    ProjectedGrid,
    resolve_grid,
)
from earth2studio.utils.coords import (
    E2S_DYNAMIC_DIMS,
    E2S_KIND,
    E2S_SCHEMA_VERSION,
    E2S_STATISTICS,
    coord_array,
    handshake_dataarray,
)
from earth2studio.utils.time_statistics import (
    apply_time_statistic,
    source_times,
    time_statistic_metadata,
)

TIME = np.array([np.datetime64("2024-01-02T00", "s")])
GRID = LatLonGrid(np.array([2.0, 1.0, 0.0]), np.array([0.0, 1.0, 2.0]))


class AnalysisSource:
    def __init__(self, grid=GRID, attrs=None):
        self.grid = grid
        self.attrs = attrs or {}
        self.requests = []

    def __call__(self, time, variable):
        self.requests.append((np.array(time), np.array(variable)))
        coords = self.grid.coords()
        lat, lon = xr.broadcast(coords["lat"], coords["lon"])
        hours = (time - TIME[0]) / np.timedelta64(1, "h")
        values = hours.reshape((-1, 1) + (1,) * len(self.grid.dims))
        values = values + (lat.values + 2 * lon.values)[None, None]
        return xr.DataArray(
            np.broadcast_to(values, (len(time), len(variable), *self.grid.shape)),
            dims=("time", "variable", *self.grid.dims),
            coords={"time": time, "variable": variable, **dict(coords)},
            attrs={"source": "offline", **self.attrs},
            name="weather",
        )


class ForecastSource(AnalysisSource):
    def __call__(self, time, lead_time, variable):
        self.requests.append((np.array(time), np.array(lead_time), np.array(variable)))
        arrays = []
        for lead in lead_time:
            array = super().__call__(time + lead, variable).assign_coords(time=time)
            arrays.append(array.expand_dims(lead_time=[lead], axis=1))
        return xr.concat(arrays, "lead_time")


class NativeAnalysisSource(AnalysisSource):
    lexicon = type("Lexicon", (), {"TIME_STATISTICS": ("mean", "sum", "min", "max")})

    def __call__(self, time, variable):
        self.requests.append((np.array(time), np.array(variable)))
        fields, metadata = [], {}
        for label in variable:
            base, _, modifier = label.partition(":")
            if not modifier:
                fields.append(AnalysisSource(self.grid)(time, np.array([label])))
                continue
            targets = []
            for target in time:
                samples = source_times(modifier, target, np.timedelta64(1, "h"))
                raw = AnalysisSource(self.grid)(samples, np.array([base]))
                reduced = apply_time_statistic(
                    raw, modifier, target, np.timedelta64(1, "h")
                )
                targets.append(reduced.expand_dims(time=[target]))
            fields.append(xr.concat(targets, "time").assign_coords(variable=[label]))
            metadata[label] = time_statistic_metadata(modifier)
        array = xr.concat(fields, "variable")
        array.attrs.update(self.attrs)
        array.attrs[E2S_STATISTICS] = metadata
        return array


class NativeForecastSource(NativeAnalysisSource):
    def __call__(self, time, lead_time, variable):
        self.requests.append((np.array(time), np.array(lead_time), np.array(variable)))
        return xr.concat(
            [
                super(NativeForecastSource, self)
                .__call__(time + lead, variable)
                .assign_coords(time=time)
                .expand_dims(lead_time=[lead], axis=1)
                for lead in lead_time
            ],
            "lead_time",
        )


def request(variables=("a",), grid=GRID, **kwargs):
    dims = resolve_grid(grid).dims if isinstance(grid, str) else grid.dims
    return coord_array(
        ("batch", "time", "lead_time", "variable", *dims),
        {"lead_time": [np.timedelta64(0, "h")], "variable": list(variables)},
        dynamic=("batch", "time"),
        grid=grid,
        **kwargs,
    )


def test_default_field_array():
    array = fetch_data(AnalysisSource(), TIME, np.array(["a"]))
    assert isinstance(array, xr.DataArray)
    assert array.dims == ("time", "lead_time", "variable", "lat", "lon")
    assert array.name == "weather"
    assert array.attrs["source"] == "offline"
    assert array.attrs == {"source": "offline"}
    np.testing.assert_allclose(array[0, 0, 0], [[2, 4, 6], [1, 3, 5], [0, 2, 4]])


@pytest.mark.parametrize("forecast", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float16, np.float32])
def test_floating_fields_cast_to_float32(forecast, dtype):
    class Analysis(AnalysisSource):
        def __call__(self, time, variable):
            da = super().__call__(time, variable)
            return da.copy(data=np.asarray(da.values, dtype=dtype))

    class Forecast(ForecastSource):
        def __call__(self, time, lead_time, variable):
            da = super().__call__(time, lead_time, variable)
            return da.copy(data=np.asarray(da.values, dtype=dtype))

    source = Forecast() if forecast else Analysis()
    array = fetch_data(source, TIME, np.array(["a"]))
    assert array.dtype == np.float32
    np.testing.assert_allclose(array[0, 0, 0], [[2, 4, 6], [1, 3, 5], [0, 2, 4]])


@pytest.mark.parametrize("forecast", [False, True])
def test_repeated_timestamps(forecast):
    times = np.repeat(TIME, 3)
    source = ForecastSource() if forecast else AnalysisSource()
    array = fetch_data(source, times, np.array(["a"]))
    assert array.shape[0] == 3
    np.testing.assert_allclose(array[2, 0, 0], [[2, 4, 6], [1, 3, 5], [0, 2, 4]])


@pytest.mark.parametrize("forecast", [False, True])
def test_mislabelled_times_name_the_source(forecast):
    """A source returning other time labels raises a clear error, not a KeyError."""

    def snap(da):
        return da.assign_coords(time=da.time - np.timedelta64(3, "h"))

    class Snapping(AnalysisSource):
        def __call__(self, time, variable):
            return snap(super().__call__(time, variable))

    class SnappingForecast(ForecastSource):
        def __call__(self, time, lead_time, variable):
            return snap(super().__call__(time, lead_time, variable))

    source = SnappingForecast() if forecast else Snapping()
    with pytest.raises(ValueError, match="Snapping\\w* returned time labels"):
        fetch_data(
            source,
            TIME,
            np.array(["a"]),
            lead_time=np.array([6], dtype="timedelta64[h]"),
        )

    class ShiftedLeads(ForecastSource):
        def __call__(self, time, lead_time, variable):
            da = super().__call__(time, lead_time, variable)
            return da.assign_coords(lead_time=da.lead_time + np.timedelta64(1, "h"))

    with pytest.raises(ValueError, match="ShiftedLeads returned lead_time labels"):
        fetch_data(ShiftedLeads(), TIME, np.array(["a"]))


def test_integer_fields_keep_dtype():
    class Source(AnalysisSource):
        def __call__(self, time, variable):
            da = super().__call__(time, variable)
            return da.copy(data=da.values.astype(np.int32))

    assert fetch_data(Source(), TIME, np.array(["a"])).dtype == np.int32


@pytest.mark.parametrize("source_cls", [AnalysisSource, ForecastSource])
def test_unsupported_statistics_rejected_before_fetch(source_cls):
    source = source_cls()
    with pytest.raises(ValueError, match="does not support temporal statistic 'mean'"):
        fetch_data(source, TIME, np.array(["a", "a:mean:3h"]))
    assert not source.requests


def test_sampling_override_removed():
    source = AnalysisSource()
    with pytest.raises(TypeError, match="unexpected keyword argument 'delta_t'"):
        fetch_data(source, TIME, np.array(["a"]), delta_t=np.timedelta64(1, "h"))
    assert not source.requests


def test_source_variable_order_is_respected():
    class ReorderedSource(AnalysisSource):
        def __call__(self, time, variable):
            array = super().__call__(time, variable)
            array = array + xr.DataArray(
                np.arange(len(variable)), dims="variable", coords={"variable": variable}
            )
            return array.isel(variable=slice(None, None, -1))

    array = fetch_data(ReorderedSource(), TIME, np.array(["a", "b"]))
    np.testing.assert_allclose(array.sel(variable="b") - array.sel(variable="a"), 1)


@pytest.mark.parametrize(
    "grid",
    [
        CurvilinearGrid(
            np.array([[0.0, 1.0], [1.0, 2.0]]), np.array([[0.0, 1.0], [0.0, 1.0]])
        ),
        ProjectedGrid(
            np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), "EPSG:4326"
        ),
        PointGrid(np.array([0.0, 1.0]), np.array([0.0, 1.0])),
    ],
)
def test_native_grid_preserves_auxiliaries(grid):
    signature = request(grid=grid)
    source = AnalysisSource(grid, attrs=signature.attrs)
    array = fetch_data(source, TIME, np.array(["a"]))
    handshake_dataarray(array, signature)
    assert array.attrs["source"] == "offline"


def test_projected_source_bilinear_regridding():
    grid = ProjectedGrid(
        np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), "EPSG:4326"
    )
    target = LatLonGrid(np.array([0.5, 1.5]), np.array([0.5, 1.5]))
    array = fetch_data(
        AnalysisSource(grid, attrs=request(grid=grid).attrs),
        TIME,
        np.array(["a"]),
        regridder=BilinearRegridder(grid, target),
    )
    assert array.dims == ("time", "lead_time", "variable", "lat", "lon")
    handshake_dataarray(array, request(grid=target))
    # The source field is linear in latitude and longitude, so bilinear is exact.
    np.testing.assert_allclose(array[0, 0, 0], [[1.5, 3.5], [2.5, 4.5]])


@pytest.mark.parametrize("source_cls", [NativeAnalysisSource, NativeForecastSource])
def test_signature_statistics_are_computed(source_cls):
    signature = request(("a:sum:3h", "b"))
    array = fetch_data(
        source_cls(attrs=request().attrs),
        TIME,
        np.array(["a:sum:3h", "b"]),
    )
    np.testing.assert_allclose(
        array.sel(variable="a:sum:3h")[0, 0], [[3, 9, 15], [0, 6, 12], [-3, 3, 9]]
    )
    np.testing.assert_allclose(
        array.sel(variable="b")[0, 0], [[2, 4, 6], [1, 3, 5], [0, 2, 4]]
    )
    handshake_dataarray(array, signature)
    assert not {E2S_KIND, E2S_SCHEMA_VERSION, E2S_DYNAMIC_DIMS} & array.attrs.keys()


@pytest.mark.parametrize("source_cls", [NativeAnalysisSource, NativeForecastSource])
def test_qualified_statistics_preserve_order_and_metadata(source_cls):
    labels = np.array(["a:mean:3h", "a", "a:max:0h:+2h"])
    array = fetch_data(source_cls(), TIME, labels)
    np.testing.assert_array_equal(array.coords["variable"], labels)
    np.testing.assert_allclose(
        array.sel(variable=labels[0])[0, 0], [[1, 3, 5], [0, 2, 4], [-1, 1, 3]]
    )
    np.testing.assert_allclose(
        array.sel(variable=labels[2])[0, 0], [[4, 6, 8], [3, 5, 7], [2, 4, 6]]
    )
    assert array.attrs[E2S_STATISTICS] == {
        labels[0]: time_statistic_metadata("mean:3h"),
        labels[2]: time_statistic_metadata("max:0h:+2h"),
    }


@pytest.mark.parametrize("source_cls", [NativeAnalysisSource, NativeForecastSource])
def test_native_time_windows(source_cls):
    times = TIME + np.array([0, 72], dtype="timedelta64[h]")
    leads = np.array([-24, 0], dtype="timedelta64[h]")
    labels = np.array(["a:mean:-1h:23h", "b:mean:0h:24h", "c:mean:-1h:23h"])
    target_grid = LatLonGrid(np.array([0.0]), np.array([0.0]))
    source = source_cls(target_grid, attrs=request(grid=target_grid).attrs)
    signature = coord_array(
        ("time", "lead_time", "variable", "lat", "lon"),
        {"lead_time": leads, "variable": labels},
        dynamic=("time",),
        grid=target_grid,
    )
    array = fetch_data(source, times, labels, leads)
    handshake_dataarray(array, signature)
    np.testing.assert_array_equal(array.time, times)
    np.testing.assert_array_equal(array.lead_time, leads)
    np.testing.assert_array_equal(array.coords["variable"], labels)
    offsets = np.array([11.5, 12.5, 11.5])
    expected = (
        np.array([0, 72])[:, None, None]
        + np.array([-24, 0])[None, :, None]
        + offsets[None, None, :]
    )
    np.testing.assert_allclose(array.values[..., 0, 0], expected)
    assert array.attrs[E2S_STATISTICS] == {
        label: time_statistic_metadata(label.partition(":")[2]) for label in labels
    }

    # fetch_data forwards target coordinates and qualified labels unchanged.
    calls = [
        call
        for call in source.requests
        if len(call) == (3 if source_cls is NativeForecastSource else 2)
    ]
    # An analysis source gets the valid times of all lead times in one request.
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][-1], labels)
    if source_cls is NativeForecastSource:
        np.testing.assert_array_equal(calls[0][0], times)
        np.testing.assert_array_equal(calls[0][1], leads)
    else:
        np.testing.assert_array_equal(
            calls[0][0], np.concatenate([times + lead for lead in leads])
        )


def test_analysis_lead_times_share_one_request_unless_valid_times_repeat():
    # Distinct valid times: one request covers every lead time.
    source = AnalysisSource()
    leads = np.array([-6, 0], dtype="timedelta64[h]")
    merged = fetch_data(source, TIME, np.array(["a"]), leads)
    assert len(source.requests) == 1
    np.testing.assert_array_equal(
        source.requests[0][0], np.concatenate([TIME + lead for lead in leads])
    )

    # Repeated valid times are separate samples, they stay one request per lead.
    source = AnalysisSource()
    times = TIME + np.array([0, 6], dtype="timedelta64[h]")
    leads = np.array([0, 6], dtype="timedelta64[h]")
    separate = fetch_data(source, times, np.array(["a"]), leads)
    assert len(source.requests) == 2
    for request_, lead in zip(source.requests, leads):
        np.testing.assert_array_equal(request_[0], times + lead)
    np.testing.assert_array_equal(merged.lead_time, np.array([-6, 0], "timedelta64[h]"))
    np.testing.assert_array_equal(separate.time, times)


def test_duplicate_normalized_quantities_fail_before_fetch():
    source = AnalysisSource()
    with pytest.raises(ValueError, match="duplicate"):
        fetch_data(source, TIME, np.array(["a:mean:3h", "a:mean:180m"]))
    assert not source.requests


@pytest.mark.parametrize(
    "regridder, expected",
    [
        (BilinearRegridder, [[1.9, 4.3], [0.7, 3.1]]),
        (NearestRegridder, [[1.5, 5.5], [-0.5, 3.5]]),
    ],
)
def test_regridding_follows_temporal_reduction(regridder, expected):
    target = LatLonGrid(np.array([1.6, 0.4]), np.array([0.4, 1.6]))
    array = fetch_data(
        NativeAnalysisSource(),
        TIME,
        np.array(["a:mean:2h"]),
        regridder=regridder(GRID, target),
    )
    np.testing.assert_array_equal(array.lat, target.latitude)
    np.testing.assert_array_equal(array.lon, target.longitude)
    np.testing.assert_allclose(array[0, 0, 0], expected, rtol=1e-6)
    assert array.attrs[E2S_STATISTICS] == {
        "a:mean:2h": time_statistic_metadata("mean:2h")
    }
    assert array.attrs["source"] == "offline"


@pytest.mark.parametrize("named", [False, True])
def test_regridded_metadata_follows_target_grid(named):
    target = resolve_grid("latlon-1deg")
    regridder = NearestRegridder(GRID, "latlon-1deg" if named else target)
    array = fetch_data(
        AnalysisSource(attrs={E2S_CRS: "EPSG:4326", "crs": "EPSG:4326"}),
        TIME,
        np.array(["a"]),
        regridder=regridder,
    )
    assert array.sizes["lat"] == 181 and array.sizes["lon"] == 360
    assert array.attrs["type"] == "LatLonGrid"
    assert array.attrs["dims"] == ["lat", "lon"]
    assert array.attrs["shape"] == [181, 360]
    assert (E2S_GRID_ID in array.attrs) is named
    handshake_dataarray(array, request(grid="latlon-1deg" if named else target))


@pytest.mark.parametrize(
    "target",
    [
        PointGrid(np.array([0.5, 1.5]), np.array([1.0, 0.5])),
        CurvilinearGrid(np.array([[0.5, 1.5]]), np.array([[1.0, 0.5]])),
        ProjectedGrid(np.array([0.5, 1.5]), np.array([0.5, 1.5]), "EPSG:4326"),
    ],
)
def test_bilinear_onto_other_target_topologies(target):
    array = fetch_data(
        AnalysisSource(),
        TIME,
        np.array(["a"]),
        regridder=BilinearRegridder(GRID, target),
    )
    handshake_dataarray(array, request(grid=target))
    lat, lon = xr.broadcast(target.coords()["lat"], target.coords()["lon"])
    np.testing.assert_allclose(array[0, 0, 0], lat + 2 * lon)


PROJECTED = ProjectedGrid(
    np.array([0.0, 1.0, 2.0]) * 1000, np.array([0.0, 1.0, 2.0]) * 1000, "EPSG:3857"
)


@pytest.mark.parametrize(
    "grid, target, expected",
    [
        # Passes through the same grid, given by equal labels or the definition.
        (GRID, GRID, None),
        (GRID, LatLonGrid(np.array([2, 1, 0]), np.array([0, 1, 2])), None),
        # Selects exact crops by label.
        (GRID, LatLonGrid(np.array([1.0, 0.0]), np.array([1.0, 2.0])), None),
        (
            PROJECTED,
            ProjectedGrid(PROJECTED.y[1:], PROJECTED.x[:2], PROJECTED.crs),
            None,
        ),
        # Otherwise takes the nearest source point: lat + 2 * lon.
        (
            GRID,
            LatLonGrid(np.array([1.6, 0.4]), np.array([0.4, 1.6])),
            [[2, 6], [0, 4]],
        ),
    ],
)
def test_target_grid_without_regridder(grid, target, expected):
    source = AnalysisSource(grid, attrs=request(grid=grid).attrs)
    array = fetch_data(source, TIME, np.array(["a"]), target_grid=target)
    handshake_dataarray(array, request(grid=target))
    if expected is None:
        native = fetch_data(source, TIME, np.array(["a"]))
        expected = native.sel(target.coords(only_index=True))[0, 0, 0]
    np.testing.assert_allclose(array[0, 0, 0], expected)
    assert array.attrs["source"] == "offline"


def test_target_grid_beyond_source_raises():
    target = LatLonGrid(np.array([20.0, 1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="beyond the source grid"):
        fetch_data(AnalysisSource(), TIME, np.array(["a"]), target_grid=target)
    # A regridder fills points without coverage explicitly.
    array = fetch_data(
        AnalysisSource(),
        TIME,
        np.array(["a"]),
        target_grid=target,
        regridder=NearestRegridder(GRID, target, max_dist_km="auto"),
    )
    assert np.isnan(array[0, 0, 0, 0, 0]) and array[0, 0, 0, 1, 0] == 3


def test_regridder_must_produce_target_grid():
    target = LatLonGrid(np.array([1.5, 0.5]), np.array([0.5, 1.5]))
    regridder = BilinearRegridder(GRID, target)
    array = fetch_data(
        AnalysisSource(), TIME, np.array(["a"]), target_grid=target, regridder=regridder
    )
    np.testing.assert_allclose(array[0, 0, 0], [[2.5, 4.5], [1.5, 3.5]])
    with pytest.raises(ValueError, match="does not match target_grid"):
        fetch_data(
            AnalysisSource(),
            TIME,
            np.array(["a"]),
            target_grid=GRID,
            regridder=regridder,
        )


def test_target_grid_needs_an_inferable_source_grid():
    class Unlabelled(AnalysisSource):
        def __call__(self, time, variable):
            array = super().__call__(time, variable)
            return array.drop_vars(["lat", "lon"]).rename(lat="a", lon="b")

    with pytest.raises(ValueError, match="Cannot determine the grid"):
        fetch_data(Unlabelled(), TIME, np.array(["a"]), target_grid=GRID)
    # Without a target the field passes through on its own coordinates.
    assert fetch_data(Unlabelled(), TIME, np.array(["a"])).dims[-2:] == ("a", "b")


def test_source_metadata_mismatch_is_not_relabelled():
    source = AnalysisSource(attrs={E2S_CRS: "EPSG:3857"})
    array = fetch_data(source, TIME, np.array(["a"]))
    assert array.attrs[E2S_CRS] == "EPSG:3857"


def test_aggregated_source_without_native_support_rejected():
    source = AnalysisSource(
        attrs={E2S_STATISTICS: {"a": time_statistic_metadata("sum:6h")}}
    )
    with pytest.raises(ValueError, match="statistic"):
        fetch_data(source, TIME, np.array(["a:sum:3h"]))
    assert not source.requests


@pytest.mark.parametrize(
    "lead", [[0], [np.datetime64("2024-01-01")], [np.timedelta64("NaT")]]
)
def test_invalid_lead_time(lead):
    with pytest.raises((TypeError, ValueError), match="lead_time"):
        fetch_data(AnalysisSource(), TIME, np.array(["a"]), np.array(lead))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_field_array():
    cp = pytest.importorskip("cupy")
    array = fetch_data(
        NativeAnalysisSource(),
        TIME,
        np.array(["a:mean:2h"]),
        device="cuda:0",
    )
    assert isinstance(array.data, cp.ndarray)
    assert array.data.device.id == 0
    np.testing.assert_allclose(
        cp.asnumpy(array.data[0, 0, 0]),
        [[1.5, 3.5, 5.5], [0.5, 2.5, 4.5], [-0.5, 1.5, 3.5]],
    )


class MemberAnalysisSource(AnalysisSource):
    """Ensemble-aware source offsetting member ``m`` by ``100 * m``.

    Members come back after ``variable`` and in reverse request order, so tests
    see ``fetch_data`` reorder them.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ensembles = []

    def _members(self, array, member):
        self.ensembles.append(None if member is None else list(member))
        if member is None:
            return array
        members = np.asarray(member)[::-1]
        offset = xr.DataArray(100.0 * members.astype(float), dims="ensemble")
        array = (array + offset).assign_coords(ensemble=members)
        return array.transpose("time", ..., "variable", "ensemble", *self.grid.dims)

    def __call__(self, time, variable, member=None):
        return self._members(super().__call__(time, variable), member)


class MemberForecastSource(MemberAnalysisSource, ForecastSource):
    def __call__(self, time, lead_time, variable, member=None):
        array = ForecastSource.__call__(self, time, lead_time, variable)
        return self._members(array, member)


@pytest.mark.parametrize("source_cls", [MemberAnalysisSource, MemberForecastSource])
def test_ensemble_members_lead_in_request_order(source_cls):
    source = source_cls()
    leads = np.array([0, 1], dtype="timedelta64[h]")
    array = fetch_data(source, TIME, np.array(["a"]), leads, member=[3, 1])
    assert array.dims == ("ensemble", "time", "lead_time", "variable", "lat", "lon")
    np.testing.assert_array_equal(array["ensemble"], [3, 1])
    base = fetch_data(source, TIME, np.array(["a"]), leads)
    assert "ensemble" not in base.dims
    np.testing.assert_allclose(array.sel(ensemble=3) - base, 300)
    np.testing.assert_allclose(array.sel(ensemble=1) - base, 100)
    # One call per lead for analysis sources, each with or without the members.
    calls = len(source.ensembles) // 2
    assert source.ensembles == [[3, 1]] * calls + [None] * calls


class MemberNativeAnalysisSource(MemberAnalysisSource, NativeAnalysisSource):
    def __call__(self, time, variable, member=None):
        array = NativeAnalysisSource.__call__(self, time, variable)
        return self._members(array, member).assign_attrs(array.attrs)


class MemberNativeForecastSource(MemberAnalysisSource, NativeForecastSource):
    def __call__(self, time, lead_time, variable, member=None):
        array = NativeForecastSource.__call__(self, time, lead_time, variable)
        return self._members(array, member).assign_attrs(array.attrs)


@pytest.mark.parametrize(
    "source_cls", [MemberNativeAnalysisSource, MemberNativeForecastSource]
)
def test_ensemble_members_reach_native_statistics(source_cls):
    labels = np.array(["a:mean:3h", "a"])
    array = fetch_data(source_cls(), TIME, labels, member=["2"])
    base = fetch_data(source_cls(), TIME, labels)
    np.testing.assert_allclose(array.sel(ensemble="2") - base, 200)
    assert array.attrs[E2S_STATISTICS] == base.attrs[E2S_STATISTICS]


def test_member_needs_an_ensemble_source():
    with pytest.raises(ValueError, match="does not select ensemble members"):
        fetch_data(AnalysisSource(), TIME, np.array(["a"]), member=[1])


@pytest.mark.parametrize("member", [[], [1, 1], [[1]]])
def test_member_must_be_distinct_members(member):
    with pytest.raises(ValueError, match="member"):
        fetch_data(MemberAnalysisSource(), TIME, np.array(["a"]), member=member)


@pytest.mark.parametrize("member", [2, np.int64(2), np.array([2]), [2]])
def test_scalar_member_keeps_the_ensemble_dimension(member):
    source = MemberAnalysisSource()
    array = fetch_data(source, TIME, np.array(["a"]), member=member)
    assert array.dims[0] == "ensemble"
    np.testing.assert_array_equal(array["ensemble"], [2])
    assert source.ensembles == [[2]]


def test_ensemble_source_must_return_members():
    class Ignores(AnalysisSource):
        def __call__(self, time, variable, member=None):
            return super().__call__(time, variable)

    with pytest.raises(ValueError, match="no ensemble dimension"):
        fetch_data(Ignores(), TIME, np.array(["a"]), member=[1])


def test_regridded_source_forwards_member():
    target = LatLonGrid(np.array([1.5, 0.5]), np.array([0.5, 1.5]))
    source = RegriddedSource(MemberAnalysisSource(), NearestRegridder(GRID, target))
    assert source.is_ensemble
    assert not RegriddedSource(
        AnalysisSource(), NearestRegridder(GRID, target)
    ).is_ensemble
    array = fetch_data(source, TIME, np.array(["a"]), member=[1, 2])
    base = fetch_data(source, TIME, np.array(["a"]))
    np.testing.assert_array_equal(array["ensemble"], [1, 2])
    np.testing.assert_allclose(array.sel(ensemble=2) - base, 200)
