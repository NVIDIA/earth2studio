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

import inspect
import json
from collections import OrderedDict
from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

from earth2studio.data import Random, fetch_data
from earth2studio.grids import LatLonGrid
from earth2studio.models.conformance import (
    check_prognostic_contract,
)
from earth2studio.models.px import FCN3
from earth2studio.models.px import fcn3 as fcn3_module
from earth2studio.utils import coord_array, coord_array_like
from earth2studio.utils.cupy import from_torch


@pytest.fixture(autouse=True)
def optional_backend(request):
    if (
        "device" in request.fixturenames
        and request.getfixturevalue("device").startswith("cuda")
        and not torch.cuda.is_available()
    ):
        pytest.skip("CUDA unavailable")
    if request.node.originalname != "test_fcn3_iter":
        pytest.importorskip("makani")


class PhooFCN3Preprocessor(torch.nn.Module):

    def __init__(
        self,
    ):
        super().__init__()
        self.register_buffer(
            "state",
            torch.randn(
                10,
            ),
        )
        self.refreshes = 0
        self.generator = None

    def set_internal_state(self, state: torch.Tensor):
        self.state = state.to(self.state.device)

    def get_internal_state(self, tensor=True):
        return self.state

    def update_internal_state(self, replace_state=True):
        self.refreshes += 1
        self.state = torch.randn((10,), generator=self.generator).to(self.state.device)


class PhooFCN3Model(torch.nn.Module):
    def __init__(self, preprocessor):
        super().__init__()
        self.preprocessor = preprocessor


class PhooFCN3ModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self._generator = None

    def forward(self, x, t, normalized_data: bool = False, replace_state: bool = False):
        # Deterministic (identity) unless set_rng() has seeded a local generator,
        # mirroring the real core model's noise-conditioned forward so that FCN3's
        # declared stochastic=True is exercisable by the conformance rollout rules.
        if self._generator is None:
            return x
        noise = torch.randn(x.shape, generator=self._generator).to(x.device)
        return x + noise

    def set_rng(self, reset: bool = True, seed: int = 333):
        if reset or self._generator is None:
            self._generator = torch.Generator().manual_seed(seed)
            self.model.preprocessor.generator = torch.Generator().manual_seed(seed)


@pytest.fixture(scope="function")
def dummy_model():
    preprocessor = PhooFCN3Preprocessor()
    model = PhooFCN3Model(preprocessor)
    return model


@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("1993-04-05T00:00")]),
        np.array(
            [
                np.datetime64("1999-10-11T12:00"),
                np.datetime64("2001-06-04T00:00"),
            ]
        ),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fcn3_call(time, device, dummy_model):

    # Spoof model
    model = PhooFCN3ModelWrapper(dummy_model)
    p = FCN3(model).to(device)

    # Create "domain coords"
    dc = {k: p.input_coords()[k] for k in ["lat", "lon"]}

    # Initialize Data Source
    r = Random(dc)

    # Get Data and convert to tensor, coords
    lead_time = p.input_coords()["lead_time"]
    variable = p.input_coords()["variable"]
    x = fetch_data(r, time, variable, lead_time, device=device)
    x.attrs.update(earth2studio_grid_id="latlon-0.25deg", earth2studio_crs="EPSG:4326")
    coords = x
    out = p(x)
    out_coords = out.coords

    if not isinstance(time, Iterable):
        time = [time]

    assert out.shape == torch.Size([len(time), 1, 72, 721, 1440])
    assert (out_coords["variable"] == p.output_coords(coords)["variable"]).all()
    assert (out_coords["time"] == time).all()
    assert out.dims == ("time", "lead_time", "variable", "lat", "lon")


@pytest.mark.parametrize(
    "ensemble",
    [1, 2],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fcn3_iter(ensemble, device, dummy_model, monkeypatch):

    time = np.array([np.datetime64("1993-04-05T00:00")])
    # Spoof model
    model = PhooFCN3ModelWrapper(dummy_model)
    p = FCN3.__new__(FCN3)
    inspect.unwrap(FCN3.__init__)(p, model, variables=np.array(["t2m"]))
    p.to(device)
    declared = p.input_coords()
    assert (
        declared.data.nbytes == 0
        and declared.attrs["earth2studio_grid_id"] == "latlon-0.25deg"
    )
    signature = coord_array(
        declared.dims,
        {"lead_time": declared.lead_time, "variable": declared.coords["variable"]},
        dynamic=("batch", "time"),
        grid=LatLonGrid([45, -45], [0, 120, 240]),
    )
    monkeypatch.setattr(p, "input_coords", lambda: signature.copy())

    # Create "domain coords"
    dc = {k: p.input_coords()[k] for k in ["lat", "lon"]}

    # Initialize Data Source
    r = Random(dc)

    # Get Data and convert to tensor, coords
    lead_time = p.input_coords()["lead_time"]
    variable = p.input_coords()["variable"]
    x = fetch_data(r, time, variable, lead_time, device=device)
    x.attrs.update(earth2studio_crs="EPSG:4326")
    x = x.expand_dims(ensemble=np.arange(ensemble))
    x = x.rename("weather")
    x = from_torch(x.e2s.to_torch()[0].to(device), coord_array_like(x), name=x.name)
    x.encoding = {"source": "fixture"}
    original = x.copy(deep=True)
    monkeypatch.setattr(
        model,
        "forward",
        lambda value, t, **kwargs: value + dummy_model.preprocessor.state[0],
    )
    p_iter = p.create_iterator(x)

    if not isinstance(time, Iterable):
        time = [time]

    # Get generator
    assert dummy_model.preprocessor.refreshes == 0
    retained = []
    for i, out in enumerate(p_iter):
        out_coords = out.coords
        assert len(out.shape) == 6
        assert out.shape == torch.Size([ensemble, len(time), 1, 1, 2, 3])
        assert (
            out_coords["variable"] == p.output_coords(p.input_coords())["variable"]
        ).all()
        assert (out_coords["ensemble"] == np.arange(ensemble)).all()
        assert out_coords["lead_time"][0] == np.timedelta64(6 * (i + 1), "h")
        assert out.name == x.name and out.encoding == x.encoding
        retained.append((out, out.copy(deep=True)))
        if i == 1:
            torch.testing.assert_close(
                out.e2s.to_torch()[0] - retained[0][0].e2s.to_torch()[0],
                retained[0][0].e2s.to_torch()[0] - x.e2s.to_torch()[0],
            )

        if i > 5:
            break
    # The iterator draws one noise state per member, then restores it each step.
    assert dummy_model.preprocessor.refreshes == ensemble
    for out, saved in retained:
        xr.testing.assert_identical(out, saved)
    xr.testing.assert_identical(x, original)
    assert retained[-1][0].e2s.to_torch()[0].device == torch.device(device)
    p_iter.close()
    monkeypatch.setattr(model, "forward", PhooFCN3ModelWrapper.forward.__get__(model))
    p.set_rng(17)
    first = p(x)
    generator = model._generator
    p.set_rng(18, reset=False)
    assert model._generator is generator
    p.set_rng(17)
    torch.testing.assert_close(
        first.e2s.to_torch()[0], p(x).e2s.to_torch()[0], rtol=0, atol=0
    )
    p.set_rng(18)
    assert not torch.equal(first.e2s.to_torch()[0], p(x).e2s.to_torch()[0])


@pytest.mark.parametrize(
    "dc",
    [
        OrderedDict({"lat": np.random.randn(720)}),
        OrderedDict({"lat": np.random.randn(720), "phoo": np.random.randn(1440)}),
        OrderedDict({"lat": np.random.randn(720), "lon": np.random.randn(1)}),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fcn3_exceptions(dc, device, dummy_model):
    time = np.array([np.datetime64("1993-04-05T00:00")])
    # Spoof model
    model = PhooFCN3ModelWrapper(dummy_model)
    p = FCN3(model).to(device)

    # Initialize Data Source
    r = Random(dc)

    # Get Data and convert to tensor, coords
    lead_time = p.input_coords()["lead_time"]
    variable = p.input_coords()["variable"]
    x = fetch_data(r, time, variable, lead_time, device=device)

    with pytest.raises((KeyError, ValueError)):
        p(x)


def test_fcn3_conformance(dummy_model):
    model = PhooFCN3ModelWrapper(dummy_model)
    p = FCN3(model)
    check_prognostic_contract(p)


def test_fcn3_legacy_disco_norm(tmp_path, monkeypatch):
    th = pytest.importorskip("torch_harmonics")
    from makani.models.networks.fourcastnet3 import AtmoSphericNeuralOperatorNet
    from packaging.version import Version

    if Version(th.__version__) < Version("0.8.1"):
        pytest.skip("Correction internals require torch-harmonics >= 0.8.1")
    from torch_harmonics.disco.convolution import _precompute_convolution_tensor_s2

    core = torch.nn.Module()
    core.params = {}
    core.model = AtmoSphericNeuralOperatorNet(
        inp_shape=(91, 180),
        out_shape=(91, 180),
        scale_factor=2,
        channel_names=["u500", "v500", "t2m"],
        aux_channel_names=["xzen"],
        atmo_embed_dim=2,
        surf_embed_dim=2,
        aux_embed_dim=2,
        num_layers=2,
        sfno_block_frequency=2,
    ).double()
    # Expected gain max(s_k, eps) / (s_k + eps) of each DISCO convolution.
    # Here s_k > eps, so old-library filter norms give the gain directly.
    # On newer libraries use unnormalized filters with library-merged quadrature.
    grids = {
        "encoder": ("equiangular", "legendre-gauss"),
        "decoder": ("equiangular", "equiangular"),
        "blocks": ("legendre-gauss", "legendre-gauss"),
    }
    gains = {}
    for name, conv in core.named_modules():
        if isinstance(conv, th.DiscreteContinuousConvS2):
            legacy = Version(th.__version__) < Version("0.9.1")
            idx, vals = conv.psi_ker_idx, conv.psi_vals
            if not legacy:
                grid_in, grid_out = next(g for k, g in grids.items() if k in name)
                idx, vals, _ = _precompute_convolution_tensor_s2(
                    (conv.nlat_in, conv.nlon_in),
                    (conv.nlat_out, conv.nlon_out),
                    conv.filter_basis,
                    grid_in=grid_in,
                    grid_out=grid_out,
                    theta_cutoff=conv.theta_cutoff,
                    basis_norm_mode="none",
                    merge_quadrature=True,
                )
                idx = idx[0]
            norm = torch.zeros(conv.kernel_size, dtype=torch.float64)
            norm.index_add_(0, idx, vals.double().abs()).div_(conv.nlat_out)
            gains[f"{name}.weight"] = (
                norm if legacy else norm.clamp_min(1e-9) / (norm + 1e-9)
            )
    assert len(gains) == 6
    before = {name: p.detach().clone() for name, p in core.named_parameters()}

    class PhooPackage:
        def get(self, path):
            (tmp_path / path).write_text(json.dumps({"channel_names": ["t2m"]}))
            return str(tmp_path / path)

    monkeypatch.setattr(fcn3_module, "load_model_package", lambda package: core)
    # Share the network across the three no-op loads, then correct it once.
    for th_version, legacy_disco_norm in (
        ("0.9.0", False),
        ("0.9.0", True),
        ("0.9.1", False),
    ):
        monkeypatch.setattr(th, "__version__", th_version)
        p = FCN3.load_model(PhooPackage(), legacy_disco_norm=legacy_disco_norm)
        assert p.model is core
        for name, param in core.named_parameters():
            assert torch.equal(param, before[name])

    p = FCN3.load_model(PhooPackage())
    assert p.model is core
    for name, param in core.named_parameters():
        if name in gains:
            loss = 1 - (param / before[name]).mean(dim=(0, 1))
            assert (loss > 1e-7).all()
            torch.testing.assert_close(loss, 1 - gains[name], rtol=0.03, atol=2e-7)
        else:
            assert torch.equal(param, before[name])


def test_fcn3_legacy_disco_norm_old_library(tmp_path, monkeypatch):
    th = pytest.importorskip("torch_harmonics")
    from packaging.version import Version

    if Version(th.__version__) >= Version("0.9.1"):
        pytest.skip("Checks the installed old-library path without version spoofing")
    core = torch.nn.Linear(2, 2)
    before = {name: p.detach().clone() for name, p in core.named_parameters()}
    (tmp_path / "config.json").write_text(json.dumps({"channel_names": ["t2m"]}))
    monkeypatch.setattr(fcn3_module, "load_model_package", lambda package: core)

    def unexpected_correction(model):
        pytest.fail("Old torch-harmonics must not enter the correction helper")

    monkeypatch.setattr(
        fcn3_module, "_restore_legacy_disco_norm", unexpected_correction
    )
    for enabled in (True, False):
        p = FCN3.load_model(
            fcn3_module.Package(str(tmp_path)), legacy_disco_norm=enabled
        )
        assert p.model is core
        for name, param in core.named_parameters():
            assert torch.equal(param, before[name])


def test_fcn3_legacy_disco_norm_other_modes(tmp_path, monkeypatch):
    th = pytest.importorskip("torch_harmonics")
    core = torch.nn.Linear(2, 2)
    core.params = {}
    before = {name: p.detach().clone() for name, p in core.named_parameters()}
    (tmp_path / "config.json").write_text(json.dumps({"channel_names": ["t2m"]}))
    monkeypatch.setattr(fcn3_module, "load_model_package", lambda package: core)
    monkeypatch.setattr(th, "__version__", "0.9.1")
    messages = []
    monkeypatch.setattr(fcn3_module.logger, "warning", messages.append)

    def unexpected_correction(model):
        pytest.fail("Non-mean normalization must not enter the correction helper")

    monkeypatch.setattr(
        fcn3_module, "_restore_legacy_disco_norm", unexpected_correction
    )
    package = fcn3_module.Package(str(tmp_path))
    for norm_mode in ("individual", "none"):
        core.params["filter_basis_norm_mode"] = norm_mode
        messages.clear()
        p = FCN3.load_model(package)
        assert p.model is core
        for name, param in core.named_parameters():
            assert torch.equal(param, before[name])
        assert any(
            repr(norm_mode) in message and "has not been restored" in message
            for message in messages
        )


def test_fcn3_legacy_disco_norm_small_norms(monkeypatch):
    th = pytest.importorskip("torch_harmonics")
    from packaging.version import Version

    if Version(th.__version__) < Version("0.8.1"):
        pytest.skip("Correction internals require torch-harmonics >= 0.8.1")
    from makani.models.networks.fourcastnet3 import DiscreteContinuousDecoder
    from torch_harmonics.disco import convolution
    from torch_harmonics.quadrature import precompute_latitudes

    # Isolate the gain calculation with known filter integrals: zero, below,
    # at, and above epsilon. Avoid constructing a full high-resolution network.
    core = torch.nn.Module()
    core.params = {}
    core.decoder = DiscreteContinuousDecoder.__new__(DiscreteContinuousDecoder)
    torch.nn.Module.__init__(core.decoder)
    conv = th.DiscreteContinuousConvS2.__new__(th.DiscreteContinuousConvS2)
    torch.nn.Module.__init__(conv)
    core.decoder.conv = conv
    conv.nlat_in = conv.nlat_out = conv.nlon_in = conv.nlon_out = 2
    conv.filter_basis = SimpleNamespace(kernel_size=4)
    conv.theta_cutoff = 1.0
    conv.weight = torch.nn.Parameter(torch.ones(1, 1, 4, dtype=torch.float64))
    idx = torch.tensor([[0, 1, 2, 3], [0, 0, 0, 0], [0, 0, 0, 0]])
    quad = precompute_latitudes(2, grid="equiangular")[1].double()[0]
    vals = torch.tensor([0.0, 0.5e-9, 1e-9, 2e-9], dtype=torch.float64) * 8 / quad
    monkeypatch.setattr(
        convolution,
        "_precompute_convolution_tensor_s2",
        lambda *a, **kw: (idx, vals, None),
    )
    assert fcn3_module._restore_legacy_disco_norm(core) == 1
    torch.testing.assert_close(
        conv.weight.flatten(),
        torch.tensor([1.0, 2 / 3, 0.5, 2 / 3], dtype=torch.float64),
    )


@pytest.fixture(scope="function")
def model() -> FCN3:
    package = FCN3.load_default_package()
    p = FCN3.load_model(package)
    return p


@pytest.mark.package
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fcn3_load_package(device, model):
    torch.cuda.empty_cache()
    # Test the cached model package FCN3
    model.to(device)


# Will not test while we do not have 80GB GPU cards
# in CI
# @pytest.mark.package
# @pytest.mark.timeout(360)
# @pytest.mark.parametrize("device", ["cuda:0"])
# def test_fcn3_package(device, model):
#     torch.cuda.empty_cache()
#     time = np.array([np.datetime64("1993-04-05T00:00")])
#     # Test the cached model package FCN3
#     p = model.to(device)

#     # Create "domain coords"
#     dc = {k: p.input_coords()[k] for k in ["lat", "lon"]}

#     # Initialize Data Source
#     r = Random(dc)

#     # Get Data and convert to tensor, coords
#     lead_time = p.input_coords()["lead_time"]
#     variable = p.input_coords()["variable"]
#     x, coords = fetch_data(r, time, variable, lead_time, device=device)

#     out, out_coords = p(x, coords)

#     if not isinstance(time, Iterable):
#         time = [time]

#     assert out.shape == torch.Size([len(time), 1, 72, 721, 1440])
#     assert (out_coords["variable"] == p.output_coords(coords)["variable"]).all()
#     handshake_dim(out_coords, "lon", 4)
#     handshake_dim(out_coords, "lat", 3)
#     handshake_dim(out_coords, "variable", 2)
#     handshake_dim(out_coords, "lead_time", 1)
#     handshake_dim(out_coords, "time", 0)
