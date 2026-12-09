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

from collections import OrderedDict

import numpy as np
import pytest
import torch
import xarray as xr

from earth2studio.statistics import (
    Metric,
    csi,
    ets,
    far,
    frequency_bias,
    lat_weight,
    pod,
)
from earth2studio.utils.coords import handshake_coords
from earth2studio.utils.cupy import backend, from_torch

METRICS = [pod, far, csi, ets, frequency_bias]


def _to_np(z: xr.DataArray) -> np.ndarray:
    return z.e2s.to_torch()[0].cpu().numpy()


def _reference(
    metric: type, x: np.ndarray, y: np.ndarray, threshold: float, w: np.ndarray
) -> float:
    """Score from explicitly weighted contingency counts"""
    fc, ob = x >= threshold, y >= threshold
    a = np.sum(w * (fc & ob))
    c = np.sum(w * (~fc & ob))
    b = np.sum(w * (fc & ~ob))
    d = np.sum(w * (~fc & ~ob))
    with np.errstate(divide="ignore", invalid="ignore"):
        if metric is pod:
            return a / (a + c)
        if metric is far:
            return b / (a + b)
        if metric is csi:
            return a / (a + b + c)
        if metric is frequency_bias:
            return (a + b) / (a + c)
        ar = (a + c) * (a + b) / (a + b + c + d)
        return (a - ar) / (a + b + c - ar)


def _station_pair(device: str) -> tuple[xr.DataArray, xr.DataArray]:
    # Threshold 1: hits at 0,1, misses at 3,4, false alarms at 2,5, correct
    # negatives at 6,7. Threshold 0: every point is a hit.
    coords = OrderedDict({"station": np.arange(8)})
    x = torch.tensor([2, 2, 2, 0, 0, 2, 0, 0], dtype=torch.float32, device=device)
    y = torch.tensor([2, 2, 0, 2, 2, 0, 0, 0], dtype=torch.float32, device=device)
    return from_torch(x, coords), from_torch(y, coords)


@pytest.mark.parametrize(
    "metric,expected",
    [
        (pod, [0.5, 1.0]),
        (far, [0.5, 0.0]),
        (csi, [1.0 / 3.0, 1.0]),
        (ets, [0.0, np.nan]),
        (frequency_bias, [1.0, 1.0]),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_categorical_known_table(metric, expected, device: str) -> None:
    x, y = _station_pair(device)
    score = metric(["station"], thresholds=[1.0, 0.0])
    z = score(x, y)
    assert z.dims == ("threshold",)
    np.testing.assert_allclose(z.coords["threshold"].values, [1.0, 0.0])
    np.testing.assert_allclose(_to_np(z), expected, equal_nan=True)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_categorical_perfect_forecast(metric, device: str) -> None:
    _, y = _station_pair(device)
    z = metric(["station"], thresholds=1.0)(y, y)
    perfect = {pod: 1.0, far: 0.0, csi: 1.0, ets: 1.0, frequency_bias: 1.0}
    np.testing.assert_allclose(_to_np(z), [perfect[metric]])


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_categorical_undefined_is_nan(metric, device: str) -> None:
    # No event forecast or observed, so every denominator is zero
    x, y = _station_pair(device)
    z = metric(["station"], thresholds=10.0)(x, y)
    assert np.isnan(_to_np(z)).all()


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_categorical_weighted_reference(metric, device: str) -> None:
    rng = np.random.default_rng(0)
    lat = np.linspace(-90.0, 90.0, 19)
    coords = OrderedDict(
        {
            "time": np.array(
                [np.datetime64("2024-06-01T00:00"), np.datetime64("2024-06-01T06:00")]
            ),
            "variable": np.array(["tp", "t2m"]),
            "lat": lat,
            "lon": np.linspace(0.0, 360.0, 36, endpoint=False),
        }
    )
    shape = (2, 2, 19, 36)
    x_np = rng.standard_normal(shape).astype(np.float32)
    y_np = (x_np + rng.standard_normal(shape)).astype(np.float32)
    x = from_torch(torch.as_tensor(x_np, device=device), coords)
    y = from_torch(torch.as_tensor(y_np, device=device), coords)

    lw = lat_weight(torch.as_tensor(lat)).unsqueeze(1).repeat(1, 36)
    thresholds = [-0.5, 0.0, 1.0]
    score = metric(["lat", "lon"], thresholds=thresholds, weights=lw)
    z = score(x, y)
    assert isinstance(score, Metric)
    assert z.dims == ("time", "variable", "threshold")

    out = score.output_coords(x)
    assert out.dims == z.dims
    assert out.shape == z.shape
    for d in z.dims:
        handshake_coords(out, z, d)

    w = lw.numpy()
    z_np = _to_np(z)
    for t in range(2):
        for v in range(2):
            for k, thr in enumerate(thresholds):
                ref = _reference(metric, x_np[t, v], y_np[t, v], thr, w)
                np.testing.assert_allclose(z_np[t, v, k], ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_categorical_batch_update_pools_counts(metric, device: str) -> None:
    # For csi the halves score 2/4 and 0. Pooled is 2/6, not their average 1/4.
    x, y = _station_pair(device)
    full = _to_np(metric(["station"], thresholds=[1.0])(x, y))

    score = metric(["station"], thresholds=[1.0], batch_update=True)
    score(x.isel(station=slice(0, 4)), y.isel(station=slice(0, 4)))
    pooled = score(x.isel(station=slice(4, 8)), y.isel(station=slice(4, 8)))
    np.testing.assert_allclose(_to_np(pooled), full)


@pytest.mark.parametrize("nan_in", ["x", "y"])
@pytest.mark.parametrize("metric", METRICS)
def test_categorical_nan_propagates(metric, nan_in: str) -> None:
    coords = OrderedDict({"variable": np.array(["a", "b"]), "station": np.arange(8)})
    x0, y0 = _station_pair("cpu")
    x_t = torch.stack([x0.e2s.to_torch()[0]] * 2)
    y_t = torch.stack([y0.e2s.to_torch()[0]] * 2)
    (x_t if nan_in == "x" else y_t)[0, 3] = float("nan")
    z = _to_np(
        metric(["station"], thresholds=[1.0])(
            from_torch(x_t, coords), from_torch(y_t, coords)
        )
    )
    assert np.isnan(z[0]).all()
    expected = _to_np(metric(["station"], thresholds=[1.0])(x0, y0))
    np.testing.assert_allclose(z[1], expected)


def test_categorical_transposed_y() -> None:
    # y is given as (station, time). Per time step: x = [0, 1, 2, 3, 4] + 5t and
    # y is x reversed within the step, so the result depends on alignment.
    coords = OrderedDict({"time": np.arange(2), "station": np.arange(5)})
    x_t = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    y_t = x_t.flip(1)
    x = from_torch(x_t, coords)
    y = from_torch(y_t, coords).transpose("station", "time")
    z = _to_np(csi(["station"], thresholds=[3.0])(x, y))
    # t=0: forecast events at 3,4 and observed at 0,1, so csi = 0
    # t=1: every value is >= 3, so csi = 1
    np.testing.assert_allclose(z, [[0.0], [1.0]])


@pytest.mark.parametrize(
    "metric,expected",
    [
        (pod, 50.0 / 60.0),
        (far, 20.0 / 70.0),
        (csi, 50.0 / 80.0),
        # hits_random = 60 * 70 / 1000 = 4.2, so (50 - 4.2) / (80 - 4.2)
        (ets, 45.8 / 75.8),
        (frequency_bias, 70.0 / 60.0),
    ],
)
def test_categorical_asymmetric_table(metric, expected) -> None:
    # 50 hits, 10 misses, 20 false alarms, 920 correct negatives. A swap of
    # misses and false alarms would change POD, FAR and frequency bias.
    x_np = np.zeros(1000, dtype=np.float32)
    y_np = np.zeros(1000, dtype=np.float32)
    x_np[:50], y_np[:50] = 1.0, 1.0
    y_np[50:60] = 1.0
    x_np[60:80] = 1.0
    coords = OrderedDict({"station": np.arange(1000)})
    z = metric(["station"], thresholds=[0.5])(
        from_torch(torch.as_tensor(x_np), coords),
        from_torch(torch.as_tensor(y_np), coords),
    )
    np.testing.assert_allclose(_to_np(z), [expected], rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16])
def test_categorical_value_at_threshold_is_event(dtype) -> None:
    # 0.1 is not exact in binary. A value equal to the threshold in the input's
    # own precision must count as an event.
    coords = OrderedDict({"station": np.arange(4)})
    x = from_torch(torch.tensor([0.1, 0.1, 0.0, 0.0], dtype=dtype), coords)
    z = pod(["station"], thresholds=[0.1])(x, x)
    np.testing.assert_allclose(_to_np(z), [1.0])


def test_categorical_mixed_dtypes() -> None:
    # y = 0.99999 in float32 is below 1.0. It must not round up to the
    # float16 forecast precision and become an event.
    coords = OrderedDict({"station": np.arange(4)})
    x = from_torch(torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float16), coords)
    y = from_torch(torch.tensor([1.0, 0.99999, 0.0, 0.0], dtype=torch.float32), coords)
    z = frequency_bias(["station"], thresholds=[1.0])(x, y)
    np.testing.assert_allclose(_to_np(z), [2.0])


@pytest.mark.parametrize(
    "x_dtype,w_dtype,out_dtype",
    [
        (torch.float32, None, np.float32),
        (torch.float64, None, np.float64),
        (torch.float16, None, np.float32),
        (torch.int64, None, np.float32),
        (torch.bool, None, np.float32),
        (torch.float32, torch.float64, np.float32),
    ],
)
def test_categorical_output_dtype(x_dtype, w_dtype, out_dtype) -> None:
    coords = OrderedDict({"time": np.arange(2), "station": np.arange(6)})
    x = from_torch((torch.arange(12).reshape(2, 6) % 3).to(x_dtype), coords)
    weights = None if w_dtype is None else torch.ones(6, dtype=w_dtype)
    score = csi(["station"], thresholds=[1.0], weights=weights)
    z = score(x, x)
    assert z.dtype == out_dtype
    assert score.output_coords(x).dtype == z.dtype


def test_categorical_output_uses_x_coords() -> None:
    # Non-dimension coords follow x
    coords = OrderedDict({"time": np.arange(2), "station": np.arange(4)})
    x = from_torch(torch.ones(2, 4), coords).assign_coords(xonly=1)
    y = from_torch(torch.ones(2, 4), coords).assign_coords(yonly=2)
    score = csi(["station"], thresholds=[0.5])
    z = score(x, y)
    assert list(z.coords) == list(score.output_coords(x).coords)
    assert "xonly" in z.coords and "yonly" not in z.coords


def test_categorical_batch_update_weighted() -> None:
    # Pooling two time steps with weights equals one weighted call on both
    rng = np.random.default_rng(1)
    x_np = rng.standard_normal((2, 8)).astype(np.float32)
    y_np = rng.standard_normal((2, 8)).astype(np.float32)
    w = torch.tensor([3.0, 1.0, 2.0, 1.0, 4.0, 1.0, 2.0, 5.0])
    coords = OrderedDict({"time": np.arange(2), "station": np.arange(8)})
    x = from_torch(torch.as_tensor(x_np), coords)
    y = from_torch(torch.as_tensor(y_np), coords)

    full_weights = w[None].repeat(2, 1)
    full = _to_np(ets(["time", "station"], [0.0], weights=full_weights)(x, y))
    score = ets(["time", "station"], [0.0], weights=w[None], batch_update=True)
    score(x.isel(time=slice(0, 1)), y.isel(time=slice(0, 1)))
    pooled = score(x.isel(time=slice(1, 2)), y.isel(time=slice(1, 2)))
    np.testing.assert_allclose(_to_np(pooled), full, rtol=1e-6)


def test_categorical_batch_update_nan_persists() -> None:
    # A NaN pooled into a slice keeps that slice NaN on later calls. Other
    # slices are unaffected.
    coords = OrderedDict({"variable": np.array(["a", "b"]), "station": np.arange(4)})
    x_t = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
    bad = x_t.clone()
    bad[0, 0] = float("nan")
    score = csi(["station"], thresholds=[0.5], batch_update=True)
    score(from_torch(bad, coords), from_torch(x_t, coords))
    z = _to_np(score(from_torch(x_t, coords), from_torch(x_t, coords)))
    assert np.isnan(z[0]).all()
    np.testing.assert_allclose(z[1], [1.0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_categorical_torch_backend(device: str) -> None:
    x, y = _station_pair(device)
    with backend("torch"):
        xt = from_torch(x.e2s.to_torch()[0], OrderedDict({"station": np.arange(8)}))
        yt = from_torch(y.e2s.to_torch()[0], OrderedDict({"station": np.arange(8)}))
        z = csi(["station"], thresholds=[1.0])(xt, yt)
        z_t, _ = z.e2s.to_torch()
    assert z_t.device == torch.device(device)
    np.testing.assert_allclose(z_t.cpu().numpy(), [1.0 / 3.0])


@pytest.mark.parametrize("batch_update", [False, True])
def test_categorical_ets_all_events_weighted(batch_update: bool) -> None:
    # Every point is forecast and observed, so ETS is undefined. Uneven float32
    # weights must not turn rounding noise into a score of 1.
    rng = np.random.default_rng(3)
    coords = OrderedDict(
        {"time": np.arange(3), "lat": np.arange(293), "lon": np.arange(199)}
    )
    x = from_torch(torch.full((3, 293, 199), 2.0), coords)
    w = torch.as_tensor(rng.random((293, 199)), dtype=torch.float32)
    score = ets(["lat", "lon"], [1.0], weights=w, batch_update=batch_update)
    assert np.isnan(_to_np(score(x, x))).all()


def test_categorical_batch_update_precision() -> None:
    # A rare false alarm rate pooled over many float32 calls stays accurate
    coords = OrderedDict({"station": np.arange(10000)})
    y_np = np.ones(10000, dtype=np.float32)
    y_np[0] = 0.0  # one false alarm per call
    x = from_torch(torch.ones(10000), coords)
    y = from_torch(torch.as_tensor(y_np), coords)
    score = far(["station"], [0.5], batch_update=True)
    for _ in range(500):
        z = score(x, y)
    np.testing.assert_allclose(_to_np(z), [1e-4], rtol=1e-5)


def test_categorical_integer_inputs() -> None:
    # Threshold 1.5 must not truncate to 1 for integer data
    coords = OrderedDict({"station": np.arange(4)})
    x = from_torch(torch.tensor([1, 2, 1, 2]), coords)
    y = from_torch(torch.tensor([1, 2, 2, 1]), coords)
    z = csi(["station"], thresholds=[1.5])(x, y)
    np.testing.assert_allclose(_to_np(z), [1.0 / 3.0])


def test_categorical_failures() -> None:
    x, y = _station_pair("cpu")
    with pytest.raises(ValueError):
        csi([], thresholds=[1.0])
    with pytest.raises(ValueError):
        csi("station", thresholds=[1.0])
    with pytest.raises(ValueError):
        csi(["station", "station"], thresholds=[1.0])
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[[1.0, 2.0]])
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[])
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[np.nan])
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[1.0, 1.0])
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[1.0, 1.00000001])

    # Reduction dimension missing
    with pytest.raises(ValueError):
        csi(["lat"], thresholds=[1.0])(x, y)

    # Reserved threshold dimension
    coords = OrderedDict({"threshold": np.array([1.0]), "station": np.arange(8)})
    xt = from_torch(x.e2s.to_torch()[0][None], coords)
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[1.0])(xt, xt)

    # Incompatible dimensions and coordinates
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[1.0])(xt, y)
    y_shift = y.assign_coords(station=np.arange(8) + 1)
    with pytest.raises(ValueError):
        csi(["station"], thresholds=[1.0])(x, y_shift)


def test_categorical_str() -> None:
    assert str(ets(["lat", "lon"], thresholds=[1.0])) == "lat_lon_ets"
    assert (
        str(frequency_bias(["station"], thresholds=[1.0])) == "station_frequency_bias"
    )
