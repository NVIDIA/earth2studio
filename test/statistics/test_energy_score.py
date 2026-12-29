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

from earth2studio.statistics import crps, energy_score, lat_weight
from earth2studio.statistics.base import Metric
from earth2studio.statistics.energy_score import _energy_score_compute
from earth2studio.utils.coords import handshake_coords
from earth2studio.utils.cupy import from_torch

lat_weights = lat_weight(torch.as_tensor(np.linspace(-90.0, 90.0, 10)))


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
        (["lat"], lat_weights),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score(
    ensemble_dimension: str,
    reduction_weights: tuple[list[str], np.ndarray],
    device: str,
    fair: bool,
) -> None:

    x_coords = OrderedDict(
        {
            "ensemble": np.arange(8),
            "time": np.array([np.datetime64("1993-04-05T00:00")]),
            "variable": np.array(["t2m", "tcwv"]),
            "lat": np.linspace(-90.0, 90.0, 10),
            "lon": np.linspace(0.0, 360.0, 20, endpoint=False),
        }
    )

    # Swap ensemble_dimension into coords (e.g. treat "time" as the ensemble dim)
    # by exchanging the dimension names, keeping the data shape (8, 1, 2, 10, 20)
    if ensemble_dimension != "ensemble":
        keys = list(x_coords.keys())
        ens_idx = keys.index("ensemble")
        mv_idx = keys.index(ensemble_dimension)
        values = list(x_coords.values())
        keys[ens_idx], keys[mv_idx] = keys[mv_idx], keys[ens_idx]
        x_coords = OrderedDict(zip(keys, values))

    x = from_torch(
        torch.randn([len(v) for v in x_coords.values()], device=device), x_coords
    )

    y_coords = copy.deepcopy(x_coords)
    y_coords.pop(ensemble_dimension)
    y_shape = [len(y_coords[c]) for c in y_coords]
    y = from_torch(torch.randn(y_shape, device=device), y_coords)

    reduction_dimensions, weights = reduction_weights
    if weights is not None:
        weights = weights.to(device)

    # Use lon as the multivariate dimension for testing
    ES = energy_score(
        ensemble_dimension,
        multivariate_dimensions=["lon"],
        reduction_dimensions=reduction_dimensions,
        weights=weights,
        fair=fair,
    )

    z = ES(x, y)
    assert isinstance(z, xr.DataArray)

    # Ensemble dim and multivariate dims should be removed
    assert ensemble_dimension not in z.dims
    assert "lon" not in z.dims
    if reduction_dimensions is not None:
        assert all(rd not in z.dims for rd in reduction_dimensions)

    # Check output coords match
    out_test_coords = ES.output_coords(x)
    assert z.dims == out_test_coords.dims
    assert z.shape == out_test_coords.shape
    for ci in z.dims:
        handshake_coords(out_test_coords, z, ci)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_fair(device: str) -> None:
    """Test fair Energy Score with > 1 ensemble members."""
    x_coords = OrderedDict(
        {
            "ensemble": np.arange(8),
            "time": np.array([np.datetime64("1993-04-05T00:00")]),
            "variable": np.array(["t2m", "tcwv"]),
            "lat": np.linspace(-90.0, 90.0, 10),
            "lon": np.linspace(0.0, 360.0, 20, endpoint=False),
        }
    )

    x = from_torch(torch.randn((8, 1, 2, 10, 20), device=device), x_coords)

    y_coords = copy.deepcopy(x_coords)
    y_coords.pop("ensemble")
    y_shape = [len(y_coords[c]) for c in y_coords]
    y = from_torch(torch.randn(y_shape, device=device), y_coords)

    ES = energy_score(
        "ensemble",
        multivariate_dimensions=["lon"],
        fair=True,
    )

    z = ES(x, y)

    assert "ensemble" not in z.dims
    assert "lon" not in z.dims
    out_test_coords = ES.output_coords(x)
    assert z.dims == out_test_coords.dims
    assert z.shape == out_test_coords.shape


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_failures(device: str) -> None:
    x_coords = OrderedDict(
        {
            "ensemble": np.arange(8),
            "time": np.array([np.datetime64("1993-04-05T00:00")]),
            "variable": np.array(["t2m", "tcwv"]),
            "lat": np.linspace(-90.0, 90.0, 10),
            "lon": np.linspace(0.0, 360.0, 20, endpoint=False),
        }
    )
    x_t = torch.randn((8, 1, 2, 10, 20), device=device)
    x = from_torch(x_t, x_coords)

    # Error: ensemble_dimension not a string
    with pytest.raises(ValueError):
        energy_score(["ensemble"], multivariate_dimensions=["lon"])

    # Error: multivariate_dimensions is empty
    with pytest.raises(ValueError):
        energy_score("ensemble", multivariate_dimensions=[])

    ES = energy_score("ensemble", multivariate_dimensions=["lon"])

    # Error: ensemble_dimension in y
    with pytest.raises(ValueError):
        y_coords = copy.deepcopy(x_coords)
        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        ES(x, y)

    # Error: x and y shapes not broadcastable
    with pytest.raises(ValueError):
        y_coords = OrderedDict({"phony": np.arange(1)})
        for c in x_coords:
            if c != "ensemble":
                y_coords[c] = x_coords[c]

        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        ES(x, y)

    # Error: incompatible coordinates between x and y
    with pytest.raises(ValueError):
        y_coords = OrderedDict()
        for c in x_coords:
            if c != "ensemble":
                y_coords[c] = x_coords[c]
        y_coords["lat"] = np.linspace(-90.0, 90.0, 5)
        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        ES(x, y)

    # Error: reduction_dimension not in x
    with pytest.raises(ValueError):
        y_coords = OrderedDict()
        for c in x_coords:
            if c != "ensemble":
                y_coords[c] = x_coords[c]

        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)

        bad_x = from_torch(x_t[0], y_coords)
        ES(bad_x, y)

    # output_coords of a missing reduction dimension raises
    with pytest.raises(KeyError):
        ES.output_coords(from_torch(x_t[0], y_coords))

    # Error: fair with < 2 ensemble members
    with pytest.raises(ValueError):
        ES_fair = energy_score("ensemble", multivariate_dimensions=["lon"], fair=True)
        x1_coords = copy.deepcopy(x_coords)
        x1_coords["ensemble"] = np.arange(1)
        x1 = from_torch(torch.randn((1, 1, 2, 10, 20), device=device), x1_coords)
        y_coords = OrderedDict()
        for c in x1_coords:
            if c != "ensemble":
                y_coords[c] = x1_coords[c]
        y_shape = [len(y_coords[c]) for c in y_coords]
        y = from_torch(torch.randn(y_shape, device=device), y_coords)
        ES_fair(x1, y)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_accuracy(
    device: str, rtol: float = 1e-2, atol: float = 1e-2
) -> None:
    """Test Energy Score accuracy against brute-force computation."""
    torch.manual_seed(42)
    M = 50
    D = 5

    # Generate ensemble and truth
    x = torch.randn((M, D), device=device, dtype=torch.float64)
    y = torch.randn((D,), device=device, dtype=torch.float64)

    # Manual brute-force computation
    # Term 1: (1/M) * sum_m ||x_m - y||
    term1 = torch.norm(x - y.unsqueeze(0), dim=1).mean()

    # Term 2: 1/(2*M^2) * sum_m sum_m' ||x_m - x_m'||
    dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0), p=2).squeeze(0)
    term2 = dists.sum() / (2.0 * M * M)

    expected_es = term1 - term2

    # Compute via our function
    dims = ["ensemble", "variable"]

    computed_es = _energy_score_compute(
        x,
        y,
        dims,
        ensemble_dimension="ensemble",
        multivariate_dimensions=["variable"],
        fair=False,
    )

    assert torch.allclose(
        computed_es,
        expected_es,
        rtol=rtol,
        atol=atol,
    ), f"Expected {expected_es.item()}, got {computed_es.item()}"

    # A trailing ensemble dimension must survive multivariate reduction.
    transposed_es = _energy_score_compute(
        x.T,
        y,
        ["variable", "ensemble"],
        ensemble_dimension="ensemble",
        multivariate_dimensions=["variable"],
        fair=False,
    )
    torch.testing.assert_close(transposed_es, expected_es, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("ensemble_size", [25, 26, 50])
def test_energy_score_large_mean_small_spread(device: str, ensemble_size: int) -> None:
    torch.manual_seed(42)
    x = 101325 + 10 * torch.randn((ensemble_size, 32, 64), device=device)
    y = 101325 + 10 * torch.randn((32, 64), device=device)

    x64, y64 = x.double().flatten(1), y.double().flatten()
    term1 = torch.norm(x64 - y64, dim=1).mean()
    term2 = torch.norm(x64[:, None] - x64[None], dim=-1).mean() / 2

    es = _energy_score_compute(
        x, y, ["ensemble", "lat", "lon"], "ensemble", ["lat", "lon"]
    )
    torch.testing.assert_close(es.double(), term1 - term2, rtol=1e-4, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_nonnegativity(device: str) -> None:
    """Energy Score should always be non-negative."""
    torch.manual_seed(123)
    M = 20
    x = torch.randn((M, 3, 10), device=device)
    y = torch.randn((3, 10), device=device)

    dims = ["ensemble", "variable", "lon"]

    es = _energy_score_compute(
        x,
        y,
        dims,
        ensemble_dimension="ensemble",
        multivariate_dimensions=["variable", "lon"],
        fair=False,
    )

    assert es.item() >= 0.0, f"Energy Score should be non-negative, got {es.item()}"


@pytest.mark.parametrize("fair", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_perfect_ensemble(device: str, fair: bool) -> None:
    """Energy score should be zero for a perfect deterministic ensemble."""
    torch.manual_seed(0)
    M = 10
    D = 8

    y = torch.randn((D,), device=device, dtype=torch.float64)
    x = y.unsqueeze(0).repeat(M, 1)

    dims = ["ensemble", "variable"]

    es = _energy_score_compute(
        x,
        y,
        dims,
        ensemble_dimension="ensemble",
        multivariate_dimensions=["variable"],
        fair=fair,
    )

    assert torch.allclose(
        es,
        torch.zeros_like(es),
        atol=1e-6,
    ), f"Perfect ensemble should have ES ~= 0, got {es.item()}"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_large_grid(device: str) -> None:
    """Identical members have zero spread, leaving just the spatial norm."""
    x = torch.full((2, 721, 1440), 0.1, dtype=torch.float32, device=device)
    y = torch.zeros_like(x[0])
    es = _energy_score_compute(
        x, y, ["ensemble", "lat", "lon"], "ensemble", ["lat", "lon"]
    )
    torch.testing.assert_close(es, x.new_tensor(0.1 * y.numel() ** 0.5))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_gradient_at_exact_match(device: str) -> None:
    """One matching member should not introduce NaNs into the gradient."""
    x = torch.tensor([[0.0, 0.0], [0.0, 4.0]], device=device, requires_grad=True)
    y = torch.zeros(2, device=device, requires_grad=True)
    es = _energy_score_compute(x, y, ["ensemble", "variable"], "ensemble", ["variable"])
    torch.testing.assert_close(es, x.new_tensor(1.0))

    # The matching member only contributes through the pairwise spread.
    dx, dy = torch.autograd.grad(es, (x, y))
    torch.testing.assert_close(dx, x.new_tensor([[0.0, 0.25], [0.0, 0.25]]))
    torch.testing.assert_close(dy, y.new_tensor([0.0, -0.5]))


def test_energy_score_str() -> None:
    """Test string representation."""
    ES = energy_score(
        "ensemble",
        multivariate_dimensions=["lon"],
        reduction_dimensions=["lat"],
    )
    assert str(ES) == "lat_energy_score"

    ES2 = energy_score(
        "ensemble",
        multivariate_dimensions=["lon"],
    )
    assert str(ES2) == "energy_score"


def test_energy_score_metric_protocol() -> None:
    """energy_score must conform to the Metric protocol."""
    ES = energy_score("ensemble", multivariate_dimensions=["lon"])
    assert isinstance(ES, Metric)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_multiple_mv_dims(device: str) -> None:
    """Test with multiple multivariate dimensions."""
    torch.manual_seed(99)
    M = 5
    x_coords = OrderedDict(
        {
            "ensemble": np.arange(M),
            "time": np.array([np.datetime64("2024-01-01")]),
            "variable": np.array(["t2m", "u10m"]),
            "lat": np.linspace(-90.0, 90.0, 10),
            "lon": np.linspace(0.0, 360.0, 20, endpoint=False),
        }
    )

    y_coords = copy.deepcopy(x_coords)
    y_coords.pop("ensemble")

    x = from_torch(torch.randn((M, 1, 2, 10, 20), device=device), x_coords)
    y = from_torch(torch.randn((1, 2, 10, 20), device=device), y_coords)

    ES = energy_score(
        "ensemble",
        multivariate_dimensions=["variable", "lat", "lon"],
    )

    z = ES(x, y)

    assert "ensemble" not in z.dims
    assert "variable" not in z.dims
    assert "lat" not in z.dims
    assert "lon" not in z.dims
    assert "time" in z.dims
    out_test_coords = ES.output_coords(x)
    assert z.dims == out_test_coords.dims
    assert z.shape == out_test_coords.shape


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_energy_score_univariate_equals_crps(
    device: str, rtol: float = 1e-4, atol: float = 1e-4
) -> None:
    # For a single multivariate dimension of size 1, ES must equal CRPS.
    torch.manual_seed(7)
    M = 30

    x = torch.randn((M, 5), device=device, dtype=torch.float64)
    y = torch.randn((5,), device=device, dtype=torch.float64)

    x_coords = OrderedDict(
        {
            "ensemble": np.arange(M),
            "lat": np.linspace(-90.0, 90.0, 5),
        }
    )
    y_coords = OrderedDict({"lat": x_coords["lat"]})

    # Energy score over a single scalar 'variable' dimension (D=1) == CRPS
    # Reshape to add a size-1 variable dimension
    x_mv = x.unsqueeze(-1)  # (M, 5, 1)
    y_mv = y.unsqueeze(-1)  # (5, 1)

    es_vals = _energy_score_compute(
        x_mv,
        y_mv,
        ["ensemble", "lat", "variable"],
        ensemble_dimension="ensemble",
        multivariate_dimensions=["variable"],
        fair=False,
    )  # shape: (5,)

    # CRPS per grid point: sort ensemble members and compute
    CRPS = crps("ensemble", fair=False)
    crps_vals = CRPS(from_torch(x, x_coords), from_torch(y, y_coords))  # shape: (5,)
    crps_t = crps_vals.e2s.to_torch()[0].to(es_vals.device)

    assert torch.allclose(
        es_vals,
        crps_t,
        rtol=rtol,
        atol=atol,
    ), f"ES (D=1) should equal CRPS but max diff = {(es_vals - crps_t).abs().max().item()}"
