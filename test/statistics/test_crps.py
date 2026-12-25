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

import copy
from collections import OrderedDict

import numpy as np
import pytest
import torch
import xarray as xr

from earth2studio.statistics import crps, lat_weight
from earth2studio.statistics.crps import _crps_from_empirical_cdf
from earth2studio.utils.coords import handshake_coords
from earth2studio.utils.cupy import from_torch

lat_weights = lat_weight(torch.as_tensor(np.linspace(-90.0, 90.0, 361)))


@pytest.mark.parametrize("fair", [True, False])
@pytest.mark.parametrize(
    "ensemble_dimension",
    [
        "ensemble",
        "time",
    ],
)
@pytest.mark.parametrize(
    "reduction_weights",
    [
        (None, None),
        (["lat", "lon"], lat_weights.unsqueeze(1).repeat(1, 720)),
        (["lat", "lon"], None),
        (["lat"], lat_weights),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_crps(
    ensemble_dimension: str,
    reduction_weights: tuple[list[str], np.ndarray],
    device: str,
    fair: bool,
) -> None:

    x_coords = OrderedDict(
        {
            "ensemble": np.arange(10),
            "time": np.array([np.datetime64("1993-04-05T00:00")]),
            "variable": np.array(["t2m", "tcwv"]),
            "lat": np.linspace(-90.0, 90.0, 361),
            "lon": np.linspace(0.0, 360.0, 720, endpoint=False),
        }
    )
    x = from_torch(torch.randn((10, 1, 2, 361, 720), device=device), x_coords)

    y_coords = copy.deepcopy(x_coords)
    y_coords.pop(ensemble_dimension)
    y_shape = [len(y_coords[c]) for c in y_coords]
    y = from_torch(torch.randn(y_shape, device=device), y_coords)

    reduction_dimensions, weights = reduction_weights
    if weights is not None:
        weights = weights.to(device)
    CRPS = crps(
        ensemble_dimension,
        reduction_dimensions=reduction_dimensions,
        weights=weights,
        fair=fair,
    )

    z = CRPS(x, y)
    assert isinstance(z, xr.DataArray)
    assert ensemble_dimension not in z.dims
    if reduction_dimensions is not None:
        assert all([rd not in z.dims for rd in reduction_dimensions])

    out_test_coords = CRPS.output_coords(x)
    assert z.dims == out_test_coords.dims
    assert z.shape == out_test_coords.shape
    for ci in z.dims:
        handshake_coords(out_test_coords, z, ci)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_crps_failures(device: str) -> None:
    reduction_dimension = "ensemble"

    x_coords = OrderedDict(
        {
            "ensemble": np.arange(10),
            "time": np.array([np.datetime64("1993-04-05T00:00")]),
            "variable": np.array(["t2m", "tcwv"]),
            "lat": np.linspace(-90.0, 90.0, 361),
            "lon": np.linspace(0.0, 360.0, 720, endpoint=False),
        }
    )
    x_t = torch.randn((10, 1, 2, 361, 720), device=device)
    x = from_torch(x_t, x_coords)

    # Raise error for trying to pass a list
    with pytest.raises(ValueError):
        crps(["ensemble", "time"])

    CRPS = crps(reduction_dimension)

    # Test reduction_dimension in y error
    with pytest.raises(ValueError):
        y_coords = copy.deepcopy(x_coords)
        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        CRPS(x, y)

    # Test x and y don't have broadcastable shapes
    with pytest.raises(ValueError):
        y_coords = OrderedDict({"phony": np.arange(1)})
        for c in x_coords:
            if c != reduction_dimension:
                y_coords[c] = x_coords[c]

        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        CRPS(x, y)

    # Test incompatible coordinates between x and y
    with pytest.raises(ValueError):
        y_coords = OrderedDict()
        for c in x_coords:
            if c != reduction_dimension:
                y_coords[c] = x_coords[c]
        y_coords["lat"] = np.linspace(-90.0, 90.0, 181)
        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        CRPS(x, y)

    # Test reduction_dimension not in x
    with pytest.raises(ValueError):
        y_coords = OrderedDict({})
        for c in x_coords:
            if c != reduction_dimension:
                y_coords[c] = x_coords[c]

        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)

        x_bad = from_torch(x_t[0], y_coords)
        CRPS(x_bad, y)

    # output_coords of a missing reduction dimension raises
    with pytest.raises(KeyError):
        CRPS.output_coords(from_torch(x_t[0], y_coords))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_crps_accuracy(device: str, rtol: float = 1e-2, atol: float = 1e-2) -> None:
    # Uses eq (5) from Gneiting et al. https://doi.org/10.1175/MWR2904.1
    # crps(N(0, 1), 0.0) = 2 / sqrt(2*pi) - 1/sqrt(pi) ~= 0.23...
    x = 3.0 + torch.randn((10_000, 1), device=device, dtype=torch.float32)
    y = 3.0 + torch.zeros((1,), device=device, dtype=torch.float32)

    # Test pure crps
    c = _crps_from_empirical_cdf(x, y, dim=0)
    true_crps = (np.sqrt(2) - 1.0) / np.sqrt(np.pi)
    c = c.cpu().numpy()
    assert np.allclose(
        c,
        true_crps * np.ones([1], dtype=np.float32),
        rtol=rtol,
        atol=atol,
    )

    x = 3.0 + torch.randn((1, 10_000), device=device, dtype=torch.float32)

    # Test pure crps
    c = _crps_from_empirical_cdf(x, y, dim=1)
    c = c.cpu().numpy()
    assert np.allclose(
        c,
        true_crps * np.ones([1], dtype=np.float32),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("fair", [True, False])
def test_crps_nan_propagates(fair: bool) -> None:
    nan = float("nan")
    coords = OrderedDict({"ensemble": np.arange(3), "lat": np.arange(4)})
    # Per lat point, the ensemble members are:
    #   0: [1, 2, 3]    clean ensemble, NaN observation
    #   1: [1, 2, NaN]  one NaN member, observation above the finite members
    #   2: [NaN] * 3    all-NaN ensemble
    #   3: [1, 2, 3]    clean ensemble and observation
    x_t = torch.tensor(
        [[1.0, 1.0, nan, 1.0], [2.0, 2.0, nan, 2.0], [3.0, nan, nan, 3.0]]
    )
    y_t = torch.tensor([nan, 5.0, 1.0, 2.0])
    x = from_torch(x_t, coords)
    y = from_torch(y_t, OrderedDict({"lat": coords["lat"]}))

    z = crps("ensemble", fair=fair)(x, y)
    assert np.isnan(z.values[:3]).all()
    assert np.isfinite(z.values[3])
