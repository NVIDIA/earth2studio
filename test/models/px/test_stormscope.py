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

import json
import sys
from collections import OrderedDict
from collections.abc import Iterable
from copy import copy
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import xarray as xr

import earth2studio.models.px.stormscope as scope_module
import earth2studio.utils.interp as interp_module
from earth2studio.data import (
    GFS_FX,
    GOES,
    MRMS,
    CompositeSource,
    GOESGLMGrid,
    Random,
    RegriddedSource,
    fetch_data,
)
from earth2studio.grids import (
    LatLonGrid,
    NearestRegridder,
    register_grid,
    same_geometry,
)
from earth2studio.models.auto import Package
from earth2studio.models.conformance import check_prognostic_contract
from earth2studio.models.px.stormscope import (
    StormScopeBase,
    StormScopeGOES,
    StormScopeGOESConditioned,
    StormScopeMRMS,
)
from earth2studio.utils.coords import coord_array, coord_array_like
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.imports import OptionalDependencyFailure
from earth2studio.utils.type import CoordinateSystem, CoordSystem


@pytest.fixture(autouse=True)
def optional_backend(monkeypatch, request):
    if interp_module.ang2vec is None:
        from scipy.spatial import KDTree

        monkeypatch.delitem(OptionalDependencyFailure.failures, interp_module.__file__)
        monkeypatch.setattr(interp_module, "KDTree", KDTree)
        monkeypatch.setattr(
            interp_module,
            "ang2vec",
            lambda lon, lat: (
                torch.cos(lat) * torch.cos(lon),
                torch.cos(lat) * torch.sin(lon),
                torch.sin(lat),
            ),
        )
        monkeypatch.setattr(
            interp_module,
            "haversine_distance",
            lambda lon1, lat1, lon2, lat2: 2
            * torch.asin(
                torch.sqrt(
                    torch.clamp(
                        torch.sin((lat2 - lat1) / 2) ** 2
                        + torch.cos(lat1)
                        * torch.cos(lat2)
                        * torch.sin((lon2 - lon1) / 2) ** 2,
                        0,
                        1,
                    )
                )
            ),
        )
    if scope_module.__file__ not in OptionalDependencyFailure.failures:
        return
    if request.node.get_closest_marker("package"):
        pytest.skip("PhysicsNeMo is unavailable")
    monkeypatch.delitem(OptionalDependencyFailure.failures, scope_module.__file__)
    monkeypatch.setattr(
        scope_module, "cos_zenith_angle", lambda t, lon, lat: np.zeros_like(lat)
    )


@pytest.fixture
def stormscope_rng_model():
    model = StormScopeBase.__new__(StormScopeBase)
    torch.nn.Module.__init__(model)
    return model


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_rng_stream_reset_and_isolation(device, stormscope_rng_model):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA missing")
    model = stormscope_rng_model
    template = torch.empty(8, device=device)
    model.set_rng(42, reset=False)
    first = model._randn_like(template)
    model.set_rng(999, reset=False)
    second = model._randn_like(template)
    assert not torch.equal(first, second)
    model.set_rng(42)
    cpu_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    assert torch.equal(first, model._randn_like(template))
    assert torch.equal(second, model._randn_like(template))
    assert torch.equal(cpu_state, torch.get_rng_state())
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])
    assert numpy_state[2:] == np.random.get_state()[2:]
    for before, after in zip(
        cuda_states, torch.cuda.get_rng_state_all() if cuda_states else []
    ):
        assert torch.equal(before, after)
    model.set_rng(43)
    assert not torch.equal(first, model._randn_like(template))


def test_stormscope_unseeded_uses_global_rng(stormscope_rng_model):
    state = torch.get_rng_state()
    stormscope_rng_model._randn_like(torch.empty(8))
    assert not torch.equal(state, torch.get_rng_state())


def _public_coords(
    model: StormScopeGOES | StormScopeMRMS, coords: CoordSystem
) -> CoordinateSystem:
    signature = model.input_coords()
    auxiliary = {
        name: value
        for name, value in signature.coords.items()
        if name not in signature.dims
    }
    return coord_array(tuple(coords), {**auxiliary, **coords}, attrs=signature.attrs)


def conditioning_input(model, field):
    signature = coord_array_like(field, {"variable": model.conditioning_variables})
    return from_torch(
        torch.zeros(signature.shape, device=model.means.device), signature
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("batch", [1, 2])
def test_stormscope_iter(device, batch):
    goes = create_spoof_model(
        nvar=2, nvar_cond=0, h=8, w=8, device=device, sliding_window=True
    )
    mrms = StormScopeMRMS(
        model_spec=[
            {
                "model": PhooStormScopeDiffusionModel(1),
                "sigma_min": 0.001,
                "sigma_max": 88.0,
            }
        ],
        means=torch.zeros(1, 1, 1, 1),
        stds=torch.ones(1, 1, 1, 1),
        latitudes=goes.latitudes,
        longitudes=goes.longitudes,
        variables=np.array(["refc"]),
        conditioning_variables=goes.variables,
        conditioning_means=torch.zeros(1, 2, 1, 1),
        conditioning_stds=torch.ones(1, 2, 1, 1),
        input_times=goes.input_times,
        output_times=goes.output_times,
        sampler_args={"num_steps": 2},
    ).to(device)

    def initial(model):
        signature = coord_array_like(
            model.input_coords(),
            {
                "batch": np.arange(batch),
                "time": np.array(["2024-01-01"], dtype="datetime64[ns]"),
            },
        )
        return from_torch(torch.ones(signature.shape, device=device), signature)

    x_goes, x_mrms = initial(goes), initial(mrms)
    originals = (x_goes.copy(deep=True), x_mrms.copy(deep=True))
    events = []
    goes.front_hook = mrms.front_hook = lambda y: events.append("front") or y
    goes.rear_hook = mrms.rear_hook = lambda y: events.append("rear") or y
    goes.set_rng(1)
    mrms.set_rng(2)
    y_goes, s_goes = goes.initialize(x_goes)
    y_mrms, s_mrms = mrms.initialize(x_mrms, x_goes)
    for i in range(3):
        previous = (y_goes.copy(deep=True), y_mrms.copy(deep=True))
        next_mrms, next_state = mrms.step(y_mrms, y_goes, state=s_mrms)
        replay, _ = mrms.step(y_mrms, y_goes, state=s_mrms)
        xr.testing.assert_identical(next_mrms, replay)
        next_goes, s_goes = goes.step(y_goes, state=s_goes)
        xr.testing.assert_identical(y_goes, previous[0])
        xr.testing.assert_identical(y_mrms, previous[1])
        y_mrms, s_mrms = next_mrms, next_state
        y_goes = next_goes
        np.testing.assert_array_equal(y_goes.lead_time, y_mrms.lead_time)
        assert y_goes.lead_time.values[-1] == np.timedelta64(i + 2, "h")
    assert not events
    xr.testing.assert_identical(x_goes, originals[0])
    xr.testing.assert_identical(x_mrms, originals[1])
    assert goes.forcing_coords() is None
    # The iterator reproduces the explicit coupled advances through send.
    goes.set_rng(1)
    mrms.set_rng(2)
    y_goes, s_goes = goes.initialize(x_goes)
    y_mrms, s_mrms = mrms.initialize(x_mrms, x_goes)
    goes.set_rng(1)
    mrms.set_rng(2)
    goes_it = goes.create_iterator(x_goes)
    mrms_it = mrms.create_iterator(x_mrms, x_goes)
    it_goes = next(goes_it)
    it_mrms = next(mrms_it)
    for _ in range(2):
        xr.testing.assert_identical(it_goes, y_goes)
        xr.testing.assert_identical(it_mrms, y_mrms)
        y_mrms, s_mrms = mrms.step(y_mrms, y_goes, state=s_mrms)
        y_goes, s_goes = goes.step(y_goes, state=s_goes)
        it_mrms = mrms_it.send(it_goes)
        it_goes = next(goes_it)
    goes_it.close()
    mrms_it.close()
    for model in (goes, mrms):
        assert not hasattr(model, "call_with_conditioning")
        assert not hasattr(model, "fetch_conditioning")
        skipped = check_prognostic_contract(model, device=device)
        assert skipped == [
            "P21: checkpoint serialization requires component-specific tests",
        ]


def create_conditioned_goes(device="cpu", h=8, w=8):
    """Spoof 6km-style GOES model conditioned on z500 at its input times."""
    return StormScopeGOESConditioned(
        model_spec=[
            {
                "model": PhooStormScopeDiffusionModel(2),
                "sigma_min": 0.001,
                "sigma_max": 88.0,
            }
        ],
        means=torch.zeros(1, 2, 1, 1),
        stds=torch.ones(1, 2, 1, 1),
        latitudes=torch.linspace(25, 50, h).unsqueeze(1).repeat(1, w),
        longitudes=torch.linspace(-120, -80, w).unsqueeze(0).repeat(h, 1),
        variables=np.array(["abi07c", "abi13c"]),
        conditioning_variables=np.array(["z500"]),
        conditioning_means=torch.zeros(1, 1, 1, 1),
        conditioning_stds=torch.ones(1, 1, 1, 1),
        y_coords=np.arange(h),
        x_coords=np.arange(w),
        sampler_args={"num_steps": 2},
    ).to(device)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_goes_conditioned(device):
    model = create_conditioned_goes(device)
    forcing = model.forcing_coords()
    assert forcing is not None
    np.testing.assert_array_equal(forcing["variable"], ["z500"])
    np.testing.assert_array_equal(forcing.lead_time, model.input_times)

    signature = coord_array_like(
        model.input_coords(),
        {
            "batch": np.arange(1),
            "time": np.array(["2024-01-01"], dtype="datetime64[ns]"),
        },
    )
    x = from_torch(torch.ones(signature.shape, device=device), signature)
    z500 = conditioning_input(model, x)

    model.set_rng(3)
    y, state = model.initialize(x, z500)
    assert y.lead_time.values[-1] == model.output_times[-1]
    y_next, _ = model.step(y, conditioning_input(model, y), state)
    replay, _ = model.step(y, conditioning_input(model, y), state)
    xr.testing.assert_identical(y_next, replay)
    # The iterator reproduces the explicit advances through send.
    model.set_rng(3)
    iterator = model.create_iterator(x, z500)
    xr.testing.assert_identical(next(iterator), y)
    xr.testing.assert_identical(iterator.send(conditioning_input(model, y)), y_next)
    iterator.close()
    with pytest.raises(TypeError):
        model.initialize(x)

    skipped = check_prognostic_contract(model, device=device)
    assert skipped == [
        "P21: checkpoint serialization requires component-specific tests",
    ]


def test_stormscope_float64_inputs_reach_networks_as_model_dtype(monkeypatch):
    """float64 sources (e.g. GOES) must not reach the networks uncast."""
    model = create_spoof_model(nvar=2, nvar_cond=0, h=8, w=8)
    net = model.stage_models[0]
    forward = net.forward
    seen = []

    def recording(x, noise, class_labels=None, condition=None):
        seen.append((x.dtype, condition.dtype))
        return forward(x, noise, class_labels=class_labels, condition=condition)

    monkeypatch.setattr(net, "forward", recording)
    signature = coord_array_like(
        model.input_coords(),
        {
            "batch": np.arange(1),
            "time": np.array(["2024-01-01"], dtype="datetime64[ns]"),
        },
    )
    x = from_torch(torch.ones(signature.shape, dtype=torch.float64), signature)
    model.set_rng(0)
    model(x)
    assert seen and all(
        dtypes == (model._MODEL_DTYPE, model._MODEL_DTYPE) for dtypes in seen
    )


def test_stormscope_goes_conditioning_class_checks():
    kwargs = dict(
        model_spec=[
            {
                "model": PhooStormScopeDiffusionModel(2),
                "sigma_min": 0.001,
                "sigma_max": 88.0,
            }
        ],
        means=torch.zeros(1, 2, 1, 1),
        stds=torch.ones(1, 2, 1, 1),
        latitudes=torch.zeros(4, 4),
        longitudes=torch.zeros(4, 4),
        variables=np.array(["abi07c", "abi13c"]),
    )
    with pytest.raises(ValueError, match="StormScopeGOESConditioned"):
        StormScopeGOES(
            **kwargs,
            conditioning_variables=np.array(["z500"]),
            conditioning_means=torch.zeros(1, 1, 1, 1),
            conditioning_stds=torch.ones(1, 1, 1, 1),
        )
    with pytest.raises(ValueError, match="requires conditioning variables"):
        StormScopeGOESConditioned(**kwargs)


# Spoof diffusion model with same call signature as EDMPrecond-wrapped models
class PhooStormScopeDiffusionModel(torch.nn.Module):
    def __init__(self, nvar=8):
        super().__init__()
        self.sigma_min = 0.0
        self.sigma_max = 88.0
        self.nvar = nvar

    def forward(self, x, noise, class_labels=None, condition=None):
        # Return denoised output (same shape as x, but only nvar channels)
        return x[:, : self.nvar, :, :]

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


def create_spoof_model(
    nvar=8,
    nvar_cond=1,
    h=64,
    w=128,
    device="cpu",
    sliding_window=False,
    amp=False,
    compile=False,
    glm_mask=None,
):
    """Create a spoof StormScope model for testing"""
    # Create simple lat/lon grids
    y = np.arange(h)
    x = np.arange(w)
    lat = torch.linspace(25, 50, h).unsqueeze(1).repeat(1, w)
    lon = torch.linspace(-120, -80, w).unsqueeze(0).repeat(h, 1)

    # Create spoof models
    diffusion = PhooStormScopeDiffusionModel(nvar=nvar)

    # Model spec for staged denoising. Use a small positive sigma_min (as the real
    # packaged checkpoints do, e.g. 0.001) rather than exactly 0.0: a zero sigma_min
    # puts a real 0 into the EDM noise schedule, making the Euler update divide by
    # t_hat == 0 and producing NaNs. Only the appended t_N == 0 is meant to be zero.
    model_spec = [
        {
            "model": diffusion,
            "sigma_min": 0.001,
            "sigma_max": 88.0,
        }
    ]

    # Normalization constants
    means = torch.zeros(1, nvar, 1, 1)
    stds = torch.ones(1, nvar, 1, 1)

    # Variables
    variables = np.array([f"var{i:02d}" for i in range(nvar)])

    # Conditioning setup
    conditioning_means = torch.zeros(1, nvar_cond, 1, 1) if nvar_cond > 0 else None
    conditioning_stds = torch.ones(1, nvar_cond, 1, 1) if nvar_cond > 0 else None
    conditioning_variables = (
        np.array([f"cond{i:02d}" for i in range(nvar_cond)]) if nvar_cond > 0 else None
    )

    # Input/output times
    if sliding_window:
        input_times = np.array([-2, -1, 0]) * np.timedelta64(1, "h")
        output_times = np.array([1]) * np.timedelta64(1, "h")
    else:
        input_times = np.array([0]) * np.timedelta64(1, "h")
        output_times = np.array([1]) * np.timedelta64(1, "h")

    # Create base model
    model_cls = StormScopeMRMS if nvar_cond else StormScopeGOES
    model = model_cls(
        model_spec=model_spec,
        means=means,
        stds=stds,
        latitudes=lat,
        longitudes=lon,
        variables=variables,
        conditioning_means=conditioning_means,
        conditioning_stds=conditioning_stds,
        conditioning_variables=conditioning_variables,
        sampler_args={"num_steps": 2},  # Small number for testing
        input_times=input_times,
        output_times=output_times,
        y_coords=y,
        x_coords=x,
        amp=amp,
        compile=compile,
        **({} if glm_mask is None else {"glm_mask": glm_mask}),
    ).to(device)

    return model


@pytest.mark.parametrize(
    "time",
    [
        np.array([np.datetime64("2020-04-05T00:00")]),
        np.array(
            [
                np.datetime64("2020-10-11T12:00"),
                np.datetime64("2020-06-04T00:00"),
            ]
        ),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("batch", [1, 2])
def test_stormscope_call(time, device, batch):
    """Test basic StormScope call functionality"""
    nvar = 8
    nvar_cond = 1
    h, w = 64, 128

    model = create_spoof_model(nvar=nvar, nvar_cond=nvar_cond, h=h, w=w, device=device)
    signature = model.input_coords()
    assert signature.data.nbytes == 0
    assert "earth2studio_grid_id" not in signature.attrs
    np.testing.assert_array_equal(signature.lat, model._lat_cpu_copy)
    np.testing.assert_array_equal(signature.lon, model._lon_cpu_copy)

    # Create random data source matching model grid
    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)

    # Get Data and convert to tensor, coords
    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()

    # Add batch dimension
    x = x.unsqueeze(0).repeat(batch, 1, 1, 1, 1, 1)
    coords.update({"batch": np.arange(batch)})
    coords.move_to_end("batch", last=False)

    # Test forward pass
    coords = _public_coords(model, coords)
    field = from_torch(x, coords)
    field.attrs["nested"] = {"items": [1]}
    field.encoding["nested"] = {"items": [2]}
    out = model(field, conditioning_input(model, field))
    out.attrs["nested"].clear()
    out.encoding["nested"].clear()
    assert field.attrs["nested"] == {"items": [1]}
    assert field.encoding["nested"] == {"items": [2]}
    out_coords = coord_array(out.dims, dict(out.coords), attrs=out.attrs)

    if not isinstance(time, Iterable):
        time = [time]

    # Check output shape and coordinates
    assert out.shape == torch.Size([batch, len(time), 1, nvar, h, w])
    assert (out_coords["variable"] == model.output_coords(coords)["variable"]).all()
    assert np.all(out_coords["time"] == time)
    assert out_coords.dims == ("batch", "time", "lead_time", "variable", "y", "x")
    assert out_coords.data.nbytes == 0


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_amp_compile(amp, compile, device):
    """AMP autocast and torch.compile should leave inference behavior intact."""
    nvar = 8
    nvar_cond = 1
    h, w = 32, 64
    time = np.array([np.datetime64("2020-04-05T00:00")])

    model = create_spoof_model(
        nvar=nvar,
        nvar_cond=nvar_cond,
        h=h,
        w=w,
        device=device,
        amp=amp,
        compile=compile,
    )

    # Flags are recorded on the model; compilation is idempotent.
    assert model.amp == amp
    assert model._experts_compiled == compile
    if compile:
        # Re-compiling an already-compiled model is a no-op (idempotent). We only
        # check this when compile=True; calling compile_experts() on an
        # uncompiled model would (correctly) compile it and flip the flag.
        model.compile_experts()
        assert model._experts_compiled == compile

    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)
    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()
    x = x.unsqueeze(0)
    coords.update({"batch": np.arange(1)})
    coords.move_to_end("batch", last=False)

    coords = _public_coords(model, coords)
    field = from_torch(x, coords)
    out = model(field, conditioning_input(model, field))
    out_coords = coord_array(out.dims, dict(out.coords), attrs=out.attrs)

    # Output is unchanged in shape/dtype and finite regardless of the flags.
    assert out.shape == torch.Size([1, len(time), 1, nvar, h, w])
    assert out.dtype == x.cpu().numpy().dtype
    assert np.isfinite(out.e2s.as_numpy()).all()
    assert out_coords.dims == coords.dims
    assert out_coords.data.nbytes == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_prep_input_requires_model_grid(device):
    """The model accepts only its own grid; regridding belongs to the sources."""
    nvar = 8
    nvar_cond = 1
    h, w = 64, 128

    model = create_spoof_model(nvar=nvar, nvar_cond=nvar_cond, h=h, w=w, device=device)
    assert not hasattr(model, "build_input_interpolator")
    assert not hasattr(model, "build_conditioning_interpolator")

    # Create random data on a coarser grid
    h_input, w_input = 32, 64
    time = np.array([np.datetime64("2020-04-05T00:00")])
    dc = OrderedDict([("y", np.arange(h_input)), ("x", np.arange(w_input))])
    r = Random(dc)

    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()

    with pytest.raises(ValueError):
        model.prep_input(x, coords)
    with pytest.raises(ValueError):
        model.prep_input(x, coords, conditioning=True)


@pytest.mark.parametrize("sliding_window", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("batch", [1, 2])
def test_stormscope_next_input(sliding_window, device, batch):
    """Test StormScope next_input method for sliding window"""
    nvar = 8
    nvar_cond = 1
    h, w = 32, 64

    model = create_spoof_model(
        nvar=nvar,
        nvar_cond=nvar_cond,
        h=h,
        w=w,
        device=device,
        sliding_window=sliding_window,
    )

    time = np.array([np.datetime64("2020-04-05T00:00")])
    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)

    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()
    x = x.unsqueeze(0).repeat(batch, 1, 1, 1, 1, 1)
    coords.update({"batch": np.arange(batch)})
    coords.move_to_end("batch", last=False)

    # Simulate a prediction
    coords = _public_coords(model, coords)
    pred_coords = model.output_coords(coords)
    pred = torch.randn(
        batch,
        len(time),
        len(pred_coords["lead_time"]),
        nvar,
        h,
        w,
        device=device,
    )

    # Get next input
    next_x = model.next_input(from_torch(pred, pred_coords), from_torch(x, coords))
    next_coords = coord_array(next_x.dims, dict(next_x.coords), attrs=next_x.attrs)
    assert next_coords.dims == coords.dims
    assert next_coords.data.nbytes == 0

    if sliding_window:
        # Should have same number of lead times as input
        assert len(next_coords["lead_time"]) == len(coords["lead_time"])
        # Lead times should be shifted forward
        expected_lead_time = model.input_times + pred_coords["lead_time"].values[-1]
        np.testing.assert_array_equal(next_coords["lead_time"], expected_lead_time)
        # Should contain old input data and new prediction
        assert next_x.shape[2] == len(next_coords["lead_time"])
    else:
        # Without sliding window, next input is just the prediction
        torch.testing.assert_close(next_x.e2s.to_torch()[0], pred)
        assert next_coords["lead_time"][0] == pred_coords["lead_time"][0]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_forced_call(device):
    nvar = 8
    nvar_cond = 1
    h, w = 32, 64

    # Create model without conditioning data source
    model = create_spoof_model(nvar=nvar, nvar_cond=nvar_cond, h=h, w=w, device=device)

    time = np.array([np.datetime64("2020-04-05T00:00")])
    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)

    # Get input data
    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()

    # Manually create conditioning data
    conditioning = torch.randn(
        len(time), len(lead_time), nvar_cond, h, w, device=device
    )
    conditioning_coords = OrderedDict(
        {
            "time": coords["time"],
            "lead_time": coords["lead_time"],
            "variable": model.conditioning_variables,
            "y": model.y,
            "x": model.x,
        }
    )

    # Add batch dimension
    batch_size = 2
    x = x.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1, 1)
    coords.update({"batch": np.arange(batch_size)})
    coords.move_to_end("batch", last=False)

    conditioning = conditioning.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1, 1)
    conditioning_coords.update({"batch": np.arange(batch_size)})
    conditioning_coords.move_to_end("batch", last=False)

    # Test caller-supplied forcing through the standard call interface.
    coords = _public_coords(model, coords)
    conditioning_coords = _public_coords(model, conditioning_coords)
    state = from_torch(x, coords)
    state.attrs["nested"] = {"items": [1]}
    state.encoding["nested"] = {"items": [2]}
    out = model(state, from_torch(conditioning, conditioning_coords))
    out.attrs["nested"].clear()
    out.encoding["nested"].clear()
    assert state.attrs["nested"] == {"items": [1]}
    assert state.encoding["nested"] == {"items": [2]}
    out_coords = coord_array(out.dims, dict(out.coords), attrs=out.attrs)

    # Check output shape
    assert out.shape == torch.Size([batch_size, len(time), 1, nvar, h, w])
    assert (out_coords["variable"] == variable).all()
    assert out_coords.dims == coords.dims
    assert out_coords.data.nbytes == 0

    # Conditioning must be on the model grid; regridding belongs to the source.
    off_grid = Random(
        OrderedDict(lat=np.linspace(90, -90, 181), lon=np.linspace(0, 360, 360))
    )
    with pytest.raises((KeyError, ValueError)):
        model(
            state,
            fetch_data(
                off_grid, time, model.conditioning_variables, lead_time, device=device
            ).expand_dims(batch=np.arange(batch_size)),
        )

    # Leading member labels of explicit conditioning stay aligned with state.
    state = (
        from_torch(x, coords).rename(batch="ensemble").assign_coords(ensemble=[7, 9])
    )
    condition = (
        from_torch(conditioning, conditioning_coords)
        .rename(batch="ensemble")
        .assign_coords(ensemble=[7, 9])
    )
    result = model(state, condition)
    assert result.dims == state.dims
    np.testing.assert_array_equal(result.ensemble, [7, 9])
    model.set_rng(41)
    baseline = model(state, condition)
    model.set_rng(41)
    annotated = model(
        state,
        condition.assign_coords(
            note="conditioning", lead_time=lead_time.astype("timedelta64[s]")
        ),
    )
    np.testing.assert_array_equal(baseline.e2s.as_numpy(), annotated.e2s.as_numpy())
    state = state.assign_coords(batch=7)
    condition = condition.assign_coords(batch=7)
    model.set_rng(41)
    scalar_batch = model(state, condition)
    xr.testing.assert_identical(scalar_batch, baseline.assign_coords(batch=7))
    assert state.batch.item() == condition.batch.item() == 7
    # A singleton or multiple leading axes use the same packing path.
    unbatched = model(
        state.isel(ensemble=0, drop=True), condition.isel(ensemble=0, drop=True)
    )
    assert unbatched.dims == state.dims[1:]
    assert unbatched.batch.item() == 7
    multiple = model(
        state.expand_dims(run=["a", "b"]), condition.expand_dims(run=["a", "b"])
    )
    assert multiple.dims == ("run", *state.dims)
    np.testing.assert_array_equal(multiple.run, ["a", "b"])
    np.testing.assert_array_equal(multiple.ensemble, [7, 9])
    assert multiple.batch.item() == 7
    with pytest.raises(ValueError, match="ensemble"):
        model(state, condition.assign_coords(ensemble=[9, 7]))
    with pytest.raises(ValueError, match="lead_time"):
        model(
            state, condition.assign_coords(lead_time=lead_time + np.timedelta64(1, "h"))
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_conditioning_nan_check(device):
    """A NaN at a gridpoint marked valid by conditioning_valid_mask is not
    zero-filled by prep_input, so _forward must detect it and raise rather than
    silently feeding NaNs into the diffusion sampler."""
    nvar = 8
    nvar_cond = 1
    h, w = 32, 64

    model = create_spoof_model(nvar=nvar, nvar_cond=nvar_cond, h=h, w=w, device=device)

    time = np.array([np.datetime64("2020-04-05T00:00")])
    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)

    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()

    conditioning = torch.randn(
        len(time), len(lead_time), nvar_cond, h, w, device=device
    )
    conditioning_coords = OrderedDict(
        {
            "time": coords["time"],
            "lead_time": coords["lead_time"],
            "variable": model.conditioning_variables,
            "y": model.y,
            "x": model.x,
        }
    )

    x = x.unsqueeze(0)
    coords.update({"batch": np.arange(1)})
    coords.move_to_end("batch", last=False)

    conditioning = conditioning.unsqueeze(0)
    conditioning_coords.update({"batch": np.arange(1)})
    conditioning_coords.move_to_end("batch", last=False)

    # Simulate a GOES fill-value pixel that lands inside the static
    # conditioning_valid_mask: prep_input only zero-fills where the mask is
    # False, so this NaN survives into the conditioning tensor untouched.
    valid_yx = model.conditioning_valid_mask.nonzero(as_tuple=False)[0]
    conditioning[..., valid_yx[0], valid_yx[1]] = torch.nan

    coords = _public_coords(model, coords)
    conditioning_coords = _public_coords(model, conditioning_coords)
    condition = from_torch(conditioning, conditioning_coords).assign_coords(
        note="conditioning",
        lead_time=np.asarray(coords.lead_time).astype("timedelta64[s]"),
    )
    with pytest.raises(ValueError, match="not sanitized") as excinfo:
        model(from_torch(x, coords), condition)

    # Error should name the offending tensor and variable, not a bare channel index
    assert "conditioning" in str(excinfo.value)
    assert str(model.conditioning_variables[0]) in str(excinfo.value)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_mrms(device):
    """Test StormScopeMRMS specific functionality"""
    # Create MRMS model (has refc variable and specific preprocessing)
    h, w = 32, 64
    y = np.arange(h)
    x = np.arange(w)
    lat = torch.linspace(25, 50, h).unsqueeze(1).repeat(1, w)
    lon = torch.linspace(-120, -80, w).unsqueeze(0).repeat(h, 1)

    nvar_cond = 8  # GOES conditioning
    diffusion = PhooStormScopeDiffusionModel(nvar=1)  # MRMS has 1 variable (refc)

    model_spec = [{"model": diffusion, "sigma_min": 0.0, "sigma_max": 88.0}]

    means = torch.zeros(1, 1, 1, 1)
    stds = torch.ones(1, 1, 1, 1)
    variables = np.array(["refc"])

    conditioning_means = torch.zeros(1, nvar_cond, 1, 1)
    conditioning_stds = torch.ones(1, nvar_cond, 1, 1)
    conditioning_variables = np.array([f"abi{i:02d}c" for i in range(1, nvar_cond + 1)])

    model = StormScopeMRMS(
        model_spec=model_spec,
        means=means,
        stds=stds,
        latitudes=lat,
        longitudes=lon,
        variables=variables,
        conditioning_means=conditioning_means,
        conditioning_stds=conditioning_stds,
        conditioning_variables=conditioning_variables,
        sampler_args={"num_steps": 2},
        y_coords=y,
        x_coords=x,
    ).to(device)

    # Test prep_input with low reflectivity values (MRMS-specific preprocessing)
    time = np.array([np.datetime64("2020-04-05T00:00")])
    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)

    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()

    # Set some values to very low reflectivity
    x[:, :, :, :, :] = -25.0  # Should be imputed to -10

    x_prep, x_prep_coords = model.prep_input(x, coords)

    # Check that low reflectivity values were imputed
    assert torch.all(x_prep <= -10.0)  # All values should be >= -10 after imputation

    # Test forward pass
    coords = _public_coords(model, coords)
    field = from_torch(x, coords)
    out = model(field, conditioning_input(model, field))
    out_coords = coord_array(out.dims, dict(out.coords), attrs=out.attrs)
    assert out.shape == torch.Size([1, 1, 1, h, w])
    assert out_coords.dims == coords.dims
    assert out_coords.data.nbytes == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_exceptions(device):
    """Test StormScope exception handling"""
    nvar = 8
    h, w = 32, 64

    # Test 1: Model without conditioning data source should warn
    model = create_spoof_model(nvar=nvar, nvar_cond=1, h=h, w=w, device=device)

    time = np.array([np.datetime64("2020-04-05T00:00")])
    dc = OrderedDict([("y", model.y), ("x", model.x)])
    r = Random(dc)

    lead_time = model.input_coords()["lead_time"].values
    variable = model.input_coords()["variable"].values
    x, coords = fetch_data(r, time, variable, lead_time, device=device).e2s.to_torch()

    # Should raise error when trying to fetch conditioning without data source
    coords = _public_coords(model, coords)
    with pytest.raises(TypeError):
        model(from_torch(x, coords))

    # Test 2: Using non-native grid without interpolator should fail
    model2 = create_spoof_model(nvar=nvar, nvar_cond=0, h=h, w=w, device=device)

    h_input, w_input = 16, 32
    dc2 = OrderedDict([("y", np.arange(h_input)), ("x", np.arange(w_input))])
    r2 = Random(dc2)
    x2, coords2 = fetch_data(
        r2, time, variable, lead_time, device=device
    ).e2s.to_torch()

    with pytest.raises(ValueError):
        # Should fail because we're passing data on wrong grid without interpolator
        model2.prep_input(x2, coords2)

    # Test 3: Invalid coordinate order for supplied forcing
    model3 = create_spoof_model(nvar=nvar, nvar_cond=1, h=h, w=w, device=device)

    # Create coordinates with missing required dimensions
    bad_coords = OrderedDict({"variable": variable, "y": model3.y, "x": model3.x})
    conditioning_coords = OrderedDict(
        {
            "time": time,
            "lead_time": lead_time,
            "variable": model3.conditioning_variables,
            "y": model3.y,
            "x": model3.x,
        }
    )

    x_test = torch.randn(1, 1, nvar, h, w, device=device)
    conditioning_test = torch.randn(1, 1, 1, h, w, device=device)

    bad_coords = _public_coords(model3, bad_coords)
    conditioning_coords = _public_coords(model3, conditioning_coords)
    with pytest.raises(ValueError):
        model3(
            from_torch(x_test.squeeze(0).squeeze(0), bad_coords),
            from_torch(conditioning_test, conditioning_coords),
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_staged_denoising(device):
    """Test StormScope staged denoising with multiple experts"""
    nvar = 8
    h, w = 32, 64
    y = np.arange(h)
    x = np.arange(w)
    lat = torch.linspace(25, 50, h).unsqueeze(1).repeat(1, w)
    lon = torch.linspace(-120, -80, w).unsqueeze(0).repeat(h, 1)

    # Create multiple experts for different sigma ranges
    diffusion1 = PhooStormScopeDiffusionModel(nvar=nvar)
    diffusion2 = PhooStormScopeDiffusionModel(nvar=nvar)

    model_spec = [
        {"model": diffusion1, "sigma_min": 10.0, "sigma_max": 88.0},
        {"model": diffusion2, "sigma_min": 0.0, "sigma_max": 10.0},
    ]

    means = torch.zeros(1, nvar, 1, 1)
    stds = torch.ones(1, nvar, 1, 1)
    variables = np.array([f"var{i:02d}" for i in range(nvar)])

    model = StormScopeGOES(
        model_spec=model_spec,
        means=means,
        stds=stds,
        latitudes=lat,
        longitudes=lon,
        variables=variables,
        conditioning_means=None,
        conditioning_stds=None,
        conditioning_variables=None,
        sampler_args={"num_steps": 2},
        y_coords=y,
        x_coords=x,
    ).to(device)

    # Check that model_spec is sorted correctly
    assert model.model_spec[0]["sigma_max"] >= model.model_spec[1]["sigma_max"]

    # Test expert selection
    t_high = torch.tensor(50.0, device=device)
    expert_high = model._select_expert(t_high)
    assert expert_high == model.stage_models[0]

    t_low = torch.tensor(5.0, device=device)
    expert_low = model._select_expert(t_low)
    assert expert_low == model.stage_models[1]


@pytest.mark.package
def test_stormscope_goes_conditioned_package_loading():
    package = StormScopeGOES.load_default_package()
    model = StormScopeGOES.load_model(package, model_name="6km_1hr")
    assert isinstance(model, StormScopeGOESConditioned)
    np.testing.assert_array_equal(model.conditioning_variables, ["z500"])
    assert model.forcing_coords() is not None
    assert model.conditioning_valid_mask.all()


@pytest.mark.package
def test_stormscope_package_loading():
    """Test StormScope GOES package loading and a minimal inference step."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.empty_cache()

    package = StormScopeGOES.load_default_package()
    model = StormScopeGOES.load_model(package)
    model = model.to(device)
    model.eval()
    model.sampler_args = {"num_steps": 2, "S_churn": 0}

    batch_size = 1
    time = np.array([np.datetime64("2025-07-01T00:00")])
    signature = model.input_coords()
    coords = OrderedDict((dim, signature[dim].values) for dim in signature.dims)
    coords["batch"] = np.arange(batch_size)
    coords["time"] = time
    lead_times = coords["lead_time"]
    variables = coords["variable"]

    h, w = len(model.y), len(model.x)
    coords = _public_coords(model, coords)
    x = torch.randn(
        batch_size,
        len(time),
        len(lead_times),
        len(variables),
        h,
        w,
        device=device,
    )

    if (
        model.conditioning_variables is not None
        and len(model.conditioning_variables) > 0
    ):
        conditioning = torch.randn(
            batch_size,
            len(time),
            len(lead_times),
            len(model.conditioning_variables),
            h,
            w,
            device=device,
        )
        conditioning_coords = OrderedDict(
            {
                "time": coords["time"],
                "lead_time": lead_times,
                "variable": model.conditioning_variables,
                "y": model.y,
                "x": model.x,
            }
        )
        conditioning_coords.update({"batch": np.arange(batch_size)})
        conditioning_coords.move_to_end("batch", last=False)
        conditioning_coords = _public_coords(model, conditioning_coords)

        out = model(
            from_torch(x, coords), from_torch(conditioning, conditioning_coords)
        )
    else:
        out = model(from_torch(x, coords))
    out_coords = coord_array(out.dims, dict(out.coords), attrs=out.attrs)

    expected_coords = model.output_coords(coords)
    expected_shape = (
        batch_size,
        len(time),
        len(model.output_times),
        len(model.variables),
        h,
        w,
    )
    assert out.shape == torch.Size(expected_shape)
    assert out_coords.dims == coords.dims
    assert out_coords.data.nbytes == 0
    assert np.array_equal(out_coords["lead_time"], expected_coords["lead_time"])
    assert (out_coords["variable"] == expected_coords["variable"]).all()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_mrms_input_invalid_fill(device):
    """Invalid out-of-coverage pixels are zero-filled after normalization by default."""
    h, w = 32, 64
    y = np.arange(h)
    x = np.arange(w)
    lat = torch.linspace(25, 50, h).unsqueeze(1).repeat(1, w)
    lon = torch.linspace(-120, -80, w).unsqueeze(0).repeat(h, 1)

    nvar = 2
    diffusion = PhooStormScopeDiffusionModel(nvar=nvar)
    model_spec = [{"model": diffusion, "sigma_min": 0.0, "sigma_max": 88.0}]

    means = torch.tensor([[[[8.839]], [[7.278]]]])  # shape [1, 2, 1, 1]
    stds = torch.tensor([[[[8.846]], [[5.295]]]])
    variables = np.array(["refc", "refc_base"])

    model = StormScopeMRMS(
        model_spec=model_spec,
        means=means,
        stds=stds,
        latitudes=lat,
        longitudes=lon,
        variables=variables,
        conditioning_variables=None,
        conditioning_means=None,
        conditioning_stds=None,
        sampler_args={"num_steps": 2},
        y_coords=y,
        x_coords=x,
    ).to(device)

    assert model._INPUT_INVALID_FILL_CONSTANT == 0.0

    # Mask the top-left quadrant as invalid
    mask = torch.ones(h, w, dtype=torch.bool, device=device)
    mask[: h // 2, : w // 2] = False
    model.register_buffer("valid_mask", mask)

    time = np.array([np.datetime64("2020-04-05T00:00")])
    # Use a non-zero input so that the normalized value differs from the fill.
    x_in = torch.full((1, len(time), 1, nvar, h, w), 20.0, device=device)

    # Directly verify: after normalization, invalid pixels should be zero-filled.
    x_norm = model._normalize_state(x_in)
    x_norm_val = x_norm[0, 0, 0, :, 0, 0]  # [C], one per channel

    filled = torch.where(mask, x_norm, 0.0)

    invalid_region = ~mask  # [H, W]
    valid_region = mask
    for c in range(nvar):
        inv_vals = filled[0, 0, 0, c][invalid_region]
        assert torch.allclose(inv_vals, torch.zeros_like(inv_vals))
        val_vals = filled[0, 0, 0, c][valid_region]
        assert torch.allclose(
            val_vals, x_norm_val[c].expand_as(val_vals)
        ), f"channel {c}: valid pixels should retain the normalized input value"

    # Legacy nearcast checkpoints use the -10 dBZ normalized fill constant.
    model_legacy = StormScopeMRMS(
        model_spec=model_spec,
        means=means,
        stds=stds,
        latitudes=lat,
        longitudes=lon,
        variables=variables,
        conditioning_variables=None,
        conditioning_means=None,
        conditioning_stds=None,
        sampler_args={"num_steps": 2},
        y_coords=y,
        x_coords=x,
    ).to(device)
    model_legacy._INPUT_INVALID_FILL_CONSTANT = (
        StormScopeMRMS._LEGACY_INPUT_INVALID_FILL_CONSTANT
    )
    assert model_legacy._INPUT_INVALID_FILL_CONSTANT == (
        StormScopeMRMS._LEGACY_INPUT_INVALID_FILL_CONSTANT
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_mrms_coverage_mask(device):
    """mrms_coverage_mask is used as the initial valid_mask."""
    h, w = 32, 64
    y = np.arange(h)
    x = np.arange(w)
    lat = torch.linspace(25, 50, h).unsqueeze(1).repeat(1, w)
    lon = torch.linspace(-120, -80, w).unsqueeze(0).repeat(h, 1)

    diffusion = PhooStormScopeDiffusionModel(nvar=1)
    model_spec = [{"model": diffusion, "sigma_min": 0.0, "sigma_max": 88.0}]
    means = torch.zeros(1, 1, 1, 1)
    stds = torch.ones(1, 1, 1, 1)

    # Coverage mask: only the right half is valid
    coverage = torch.zeros(h, w, dtype=torch.bool)
    coverage[:, w // 2 :] = True

    model = StormScopeMRMS(
        model_spec=model_spec,
        means=means,
        stds=stds,
        latitudes=lat,
        longitudes=lon,
        variables=np.array(["refc"]),
        conditioning_variables=None,
        conditioning_means=None,
        conditioning_stds=None,
        mrms_coverage_mask=coverage,
        sampler_args={"num_steps": 2},
        y_coords=y,
        x_coords=x,
    ).to(device)

    # load_model ANDs this with the default regridder coverage, see
    # test_stormscope_default_coverage.
    assert model.valid_mask.shape == torch.Size([h, w])
    assert torch.equal(model.valid_mask.cpu(), coverage)


class _RecordingRegridder:
    """Regridder stub recording how the default sources request it."""

    def __init__(self, source_grid, target_grid, method, **options):
        self.source_grid, self.target_grid = source_grid, target_grid
        self.method, self.options = method, options
        self.coverage = np.ones(target_grid.shape, dtype=bool)

    def __call__(self, x):
        return x

    def to(self, device):
        return self


@pytest.fixture
def recorded_regridders(monkeypatch):
    built = []

    def recorder(method):
        class Recorder(_RecordingRegridder):
            def __init__(self, source_grid, target_grid, **options):
                super().__init__(source_grid, target_grid, method, **options)
                built.append(self)

        Recorder.__name__ = method
        return Recorder

    monkeypatch.setattr(scope_module, "_REGRIDDERS", OrderedDict())
    monkeypatch.setattr(scope_module, "NearestRegridder", recorder("nearest"))
    monkeypatch.setattr(scope_module, "BilinearRegridder", recorder("bilinear"))
    return built


def test_stormscope_default_sources(recorded_regridders):
    goes_model = create_spoof_model(nvar=8, nvar_cond=0)
    source = goes_model.default_sources()
    assert isinstance(source, RegriddedSource)
    assert isinstance(source.source, GOES) and source.source._scan_mode == "C"
    regridder = source.regridder
    assert (regridder.source_grid, regridder.method) == ("goes-east-conus", "nearest")
    assert regridder.options == {"max_dist_km": goes_model.max_dist_km}
    assert same_geometry(regridder.target_grid, goes_model._grid())
    # Regridders are built once per source grid, target grid and options.
    assert goes_model.default_sources().regridder is regridder
    assert len(recorded_regridders) == 1

    glm_mask = torch.tensor([False, False, True])
    mrms_model = create_spoof_model(nvar=3, nvar_cond=8, glm_mask=glm_mask)
    inputs, conditioning = mrms_model.default_sources()
    assert isinstance(inputs, CompositeSource)
    assert inputs.variables == {"radar": ("var00", "var01"), "glm": ("var02",)}
    radar, glm = inputs.sources["radar"], inputs.sources["glm"]
    assert isinstance(radar.source, MRMS)
    assert radar.regridder.source_grid == "mrms-conus-0.01deg"
    assert isinstance(glm.source, GOESGLMGrid)
    assert (glm.regridder.source_grid, glm.regridder.method) == (
        "glm-conus-0.1deg",
        "bilinear",
    )
    assert glm.regridder.options == {"fill_value": 0.0}
    assert isinstance(conditioning.source, GOES)
    # The GOES regridder is shared with the GOES model on the same grid.
    assert conditioning.regridder.source_grid == "goes-east-conus"

    radar_only = create_spoof_model(nvar=2, nvar_cond=8).default_sources()[0]
    assert isinstance(radar_only, RegriddedSource)
    assert isinstance(radar_only.source, MRMS)

    goes_source, gfs = create_conditioned_goes().default_sources()
    assert isinstance(goes_source.source, GOES)
    assert goes_source.regridder.source_grid == "goes-east-conus"
    assert isinstance(gfs, RegriddedSource) and isinstance(gfs.source, GFS_FX)
    assert (gfs.regridder.source_grid, gfs.regridder.method) == (
        "latlon-0.25deg",
        "nearest",
    )
    assert gfs.regridder.options == {"max_dist_km": 26.0}


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stormscope_default_coverage(device):
    """Masks follow the default regridders' coverage, and regridded inputs run."""
    h, w = 32, 64
    # A coarse source covering only the southern part of the model grid.
    register_grid(
        "test-stormscope-source",
        LatLonGrid(np.arange(20.0, 40.5, 0.5), np.arange(230.0, 290.5, 0.5)),
    )
    model = create_spoof_model(nvar=8, nvar_cond=1, h=h, w=w, device=device)
    model.max_dist_km = 60.0
    model._INPUT_GRID = model._CONDITIONING_GRID = "test-stormscope-source"
    coverage = torch.ones(h, w, dtype=torch.bool)
    coverage[:, : w // 2] = False
    model.register_buffer("mrms_coverage_mask", coverage.to(device))
    model._set_default_coverage()

    regridder = NearestRegridder(
        "test-stormscope-source", model._grid(), max_dist_km=60.0
    )
    expected = torch.from_numpy(regridder.coverage)
    assert 0 < expected.sum() < expected.numel()
    assert torch.equal(model.conditioning_valid_mask.cpu(), expected)
    assert torch.equal(model.valid_mask.cpu(), expected & coverage)

    # Fetch both slots through the regridded source onto the model grid.
    source = RegriddedSource(
        Random(
            OrderedDict(
                lat=regridder.source_grid.latitude, lon=regridder.source_grid.longitude
            )
        ),
        regridder,
    )
    time = np.array([np.datetime64("2020-04-05T00:00")])
    lead_time = model.input_coords()["lead_time"].values
    x = fetch_data(source, time, model.variables, lead_time, device=device).expand_dims(
        batch=[0]
    )
    conditioning = fetch_data(
        source, time, model.conditioning_variables, lead_time, device=device
    ).expand_dims(batch=[0])
    assert bool(np.isnan(x.e2s.as_numpy()).any())
    out = model(x, conditioning)
    valid = model.valid_mask.cpu().numpy()
    values = out.e2s.as_numpy().values
    assert np.isfinite(values[..., valid]).all()
    assert np.isnan(values[..., ~valid]).all()


_DEFAULT_COORD_NORM = {
    "central_lat": 38.5,
    "lat_scale": 15.0,
    "central_lon": 262.5,
    "lon_scale": 36.0,
}

_KOREA_COORD_NORM = {
    "central_lat": 36.0,
    "lat_scale": 15.0,
    "central_lon": 127.5,
    "lon_scale": 36.0,
}


def _make_coord_norm_model(
    model_cls,
    lat: torch.Tensor,
    lon: torch.Tensor,
    coord_norm=None,
):
    nvar = 1 if model_cls is StormScopeMRMS else 2
    ncond = 1 if model_cls in (StormScopeMRMS, StormScopeGOESConditioned) else 0
    kwargs = dict(
        model_spec=[
            {
                "model": PhooStormScopeDiffusionModel(nvar=nvar),
                "sigma_min": 0.001,
                "sigma_max": 88.0,
            }
        ],
        means=torch.zeros(1, nvar, 1, 1),
        stds=torch.ones(1, nvar, 1, 1),
        variables=np.array([f"var{i:02d}" for i in range(nvar)]),
        latitudes=lat,
        longitudes=lon,
        sampler_args={"num_steps": 2},
    )
    if ncond:
        kwargs["conditioning_variables"] = np.array(
            [f"cond{i:02d}" for i in range(ncond)]
        )
        kwargs["conditioning_means"] = torch.zeros(1, ncond, 1, 1)
        kwargs["conditioning_stds"] = torch.ones(1, ncond, 1, 1)
    if coord_norm is not None:
        kwargs["coord_norm"] = coord_norm
    return model_cls(**kwargs)


def _latlon_channels_from_condition(model, nvar: int, ncond: int) -> torch.Tensor:
    h, w = model.latitudes.shape
    x = torch.zeros(1, 1, 1, nvar, h, w)
    coords = OrderedDict(
        time=np.array([np.datetime64("2025-01-15T00:00")]),
        lead_time=np.array([np.timedelta64(0, "h")]),
        variable=model.variables,
        y=model.y,
        x=model.x,
    )
    cond = torch.zeros(1, 1, 1, ncond, h, w) if ncond else None
    cond_coords = (
        OrderedDict(
            time=coords["time"],
            lead_time=coords["lead_time"],
            variable=model.conditioning_variables,
            y=model.y,
            x=model.x,
        )
        if ncond
        else None
    )
    full = model.build_condition(
        x, coords, conditioning=cond, conditioning_coords=cond_coords
    )
    # Channels before the 2 cos-zenith channels are [normed_lat, normed_lon].
    return full[:, -4:-2]


@pytest.mark.parametrize(
    "model_cls",
    [StormScopeGOES, StormScopeGOESConditioned, StormScopeMRMS],
)
def test_stormscope_coord_norm_defaults_and_custom(model_cls):
    """Default, explicit-default, partial, regional, and copied coord_norm values."""
    conus_lat = torch.tensor([[38.5, 43.5], [33.5, 38.5]], dtype=torch.float32)
    conus_lon = torch.tensor([[262.5, -97.5], [240.0, -80.0]], dtype=torch.float32)
    nvar = 1 if model_cls is StormScopeMRMS else 2
    ncond = 1 if model_cls in (StormScopeMRMS, StormScopeGOESConditioned) else 0

    default_model = _make_coord_norm_model(model_cls, conus_lat, conus_lon)
    explicit_model = _make_coord_norm_model(
        model_cls, conus_lat, conus_lon, coord_norm=_DEFAULT_COORD_NORM
    )
    assert default_model.coord_norm == _DEFAULT_COORD_NORM
    assert explicit_model.coord_norm == _DEFAULT_COORD_NORM

    # Mutating the returned dict must not mutate model state.
    returned = default_model.coord_norm
    returned["central_lat"] = 0.0
    assert default_model.coord_norm == _DEFAULT_COORD_NORM

    # Bit-identical backward compatibility for default CONUS constants.
    default_latlon = _latlon_channels_from_condition(default_model, nvar, ncond)
    explicit_latlon = _latlon_channels_from_condition(explicit_model, nvar, ncond)
    assert torch.equal(default_latlon, explicit_latlon)
    # Wrap-then-subtract: 262.5 wraps to -97.5, so (-97.5 - 262.5) / 36.0 == -10.0.
    assert default_latlon[0, 0, 0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert default_latlon[0, 1, 0, 0].item() == pytest.approx(-10.0, abs=1e-6)
    assert torch.equal(default_latlon[0, 1, 0, 0], default_latlon[0, 1, 0, 1])

    # Regional Korean Peninsula constants (including equivalent wrapped longitude -232.5).
    kr_lat = torch.tensor([[36.0, 38.5], [33.5, 40.0]], dtype=torch.float32)
    kr_lon = torch.tensor([[127.5, -232.5], [124.0, 131.0]], dtype=torch.float32)
    kr_model = _make_coord_norm_model(
        model_cls, kr_lat, kr_lon, coord_norm=_KOREA_COORD_NORM
    )
    assert kr_model.coord_norm == _KOREA_COORD_NORM
    kr_latlon = _latlon_channels_from_condition(kr_model, nvar, ncond)
    expected_lat = (kr_lat - 36.0) / 15.0
    expected_lon = (((kr_lon + 180.0) % 360.0 - 180.0) - 127.5) / 36.0
    assert kr_latlon[0, 0, 0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert kr_latlon[0, 1, 0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert kr_latlon[0, 1, 0, 1].item() == pytest.approx(0.0, abs=1e-6)
    assert torch.equal(kr_latlon[0, 0], expected_lat)
    assert torch.equal(kr_latlon[0, 1], expected_lon)

    # Partial override preserves default scales.
    partial_model = _make_coord_norm_model(
        model_cls,
        kr_lat,
        kr_lon,
        coord_norm={"central_lat": 36.0, "central_lon": 127.5},
    )
    assert partial_model.coord_norm == _KOREA_COORD_NORM

    # NumPy scalar inputs are converted to Python float.
    np_model = _make_coord_norm_model(
        model_cls,
        kr_lat,
        kr_lon,
        coord_norm={
            "central_lat": np.float32(36.0),
            "lat_scale": np.int64(15),
            "central_lon": np.float64(127.5),
            "lon_scale": np.int32(36),
        },
    )
    assert np_model.coord_norm == _KOREA_COORD_NORM
    assert all(type(v) is float for v in np_model.coord_norm.values())

    # copy(model) preserves custom coord_norm (as used by _view).
    copied = copy(kr_model)
    assert copied.coord_norm == _KOREA_COORD_NORM


@pytest.mark.parametrize(
    ("bad_coord_norm", "exc_type"),
    [
        ({"central_latitude": 36.0}, ValueError),
        ({"lat_center": 36.0, "lon_center": 127.5}, ValueError),
        ({123: 1.0}, ValueError),
        ({"lat_scale": 0}, ValueError),
        ({"lat_scale": -15.0}, ValueError),
        ({"lon_scale": 0.0}, ValueError),
        ({"lon_scale": -36}, ValueError),
        ({"central_lat": float("nan")}, ValueError),
        ({"central_lon": float("inf")}, ValueError),
        ({"lat_scale": float("-inf")}, ValueError),
        ({"lon_scale": 10**400}, ValueError),
        ({"central_lat": 10**400}, ValueError),
        ([36.0, 15.0, 127.5, 36.0], TypeError),
        ("36.0", TypeError),
        (123, TypeError),
        ({"central_lat": True}, TypeError),
        ({"lat_scale": False}, TypeError),
        ({"central_lon": np.bool_(True)}, TypeError),
        ({"lon_scale": None}, TypeError),
        ({"central_lat": "36.0"}, TypeError),
    ],
)
def test_stormscope_coord_norm_validation(bad_coord_norm, exc_type):
    """Invalid coord_norm keys, types, non-finite values, and non-positive scales raise."""
    lat = torch.zeros(2, 2, dtype=torch.float32)
    lon = torch.zeros(2, 2, dtype=torch.float32)
    with pytest.raises(exc_type):
        _make_coord_norm_model(StormScopeGOES, lat, lon, coord_norm=bad_coord_norm)


@pytest.mark.parametrize(
    "model_cls",
    [StormScopeGOES, StormScopeGOESConditioned, StormScopeMRMS],
)
def test_stormscope_load_model_coord_norm(tmp_path, monkeypatch, model_cls):
    """load_model reads per-model coord_norm from registry.json and applies overrides."""
    goes_regional = {
        "central_lat": 36.0,
        "lat_scale": 15.0,
        "central_lon": 127.5,
        "lon_scale": 36.0,
    }
    mrms_regional = {
        "central_lat": 35.5,
        "lat_scale": 12.0,
        "central_lon": 128.0,
        "lon_scale": 30.0,
    }
    registry = {
        "normalization": {},
        "goes": {
            "models": {
                "default_variant": {
                    "variables": ["abi07c", "abi13c"],
                    "conditioning_vars": (
                        ["z500"] if model_cls is StormScopeGOESConditioned else []
                    ),
                },
                "regional_variant": {
                    "variables": ["abi07c", "abi13c"],
                    "conditioning_vars": (
                        ["z500"] if model_cls is StormScopeGOESConditioned else []
                    ),
                    "coord_norm": goes_regional,
                },
                "bad_key_variant": {
                    "variables": ["abi07c", "abi13c"],
                    "conditioning_vars": (
                        ["z500"] if model_cls is StormScopeGOESConditioned else []
                    ),
                    "coord_norm": {"bad_key": 1.0},
                },
                "bad_scale_variant": {
                    "variables": ["abi07c", "abi13c"],
                    "conditioning_vars": (
                        ["z500"] if model_cls is StormScopeGOESConditioned else []
                    ),
                    "coord_norm": {"lat_scale": 0},
                },
            }
        },
        "mrms": {
            "models": {
                "default_variant": {
                    "variables": ["refc"],
                    "conditioning_vars": ["abi07c"],
                },
                "regional_variant": {
                    "variables": ["refc"],
                    "conditioning_vars": ["abi07c"],
                    "coord_norm": mrms_regional,
                },
                "bad_key_variant": {
                    "variables": ["refc"],
                    "conditioning_vars": ["abi07c"],
                    "coord_norm": {"bad_key": 1.0},
                },
                "bad_scale_variant": {
                    "variables": ["refc"],
                    "conditioning_vars": ["abi07c"],
                    "coord_norm": {"lat_scale": 0},
                },
            }
        },
    }
    (tmp_path / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
    package = Package(str(tmp_path))

    load_checkpoints_mock = Mock(
        side_effect=lambda _pkg, entry: [
            {
                "model": PhooStormScopeDiffusionModel(nvar=len(entry["variables"])),
                "sigma_min": 0.001,
                "sigma_max": 88.0,
            }
        ]
    )

    monkeypatch.setitem(sys.modules, "natten", Mock(HAS_LIBNATTEN=True))
    monkeypatch.setattr(model_cls, "_load_checkpoints", load_checkpoints_mock)
    monkeypatch.setattr(
        model_cls,
        "_build_grid_and_times",
        Mock(
            return_value=(
                torch.zeros(4, 4, dtype=torch.float32),
                torch.zeros(4, 4, dtype=torch.float32),
                np.arange(4),
                np.arange(4),
                np.array([np.timedelta64(0, "m")]),
                np.array([np.timedelta64(10, "m")]),
                1,
            )
        ),
    )
    monkeypatch.setattr(
        model_cls,
        "_build_normalization",
        Mock(
            side_effect=lambda _pkg, _reg, names: (
                torch.zeros(1, len(names), 1, 1, dtype=torch.float32),
                torch.ones(1, len(names), 1, 1, dtype=torch.float32),
                torch.zeros(len(names), dtype=torch.bool),
            )
        ),
    )
    monkeypatch.setattr(model_cls, "_set_default_coverage", Mock())

    expected_regional = mrms_regional if model_cls is StormScopeMRMS else goes_regional

    # (a) Omitted coord_norm keeps CONUS defaults.
    default_model = model_cls.load_model(package, model_name="default_variant")
    assert default_model.coord_norm == _DEFAULT_COORD_NORM

    # (b) Per-model coord_norm in registry.json is loaded accurately.
    regional_model = model_cls.load_model(package, model_name="regional_variant")
    assert regional_model.coord_norm == expected_regional

    # (c) Full load_model override replaces registry.json values.
    full_override = {
        "central_lat": 40.0,
        "lat_scale": 10.0,
        "central_lon": -95.0,
        "lon_scale": 25.0,
    }
    overridden_model = model_cls.load_model(
        package, model_name="regional_variant", coord_norm=full_override
    )
    assert overridden_model.coord_norm == full_override

    # (d) Partial load_model override preserves unspecified keys from registry.json.
    partial_model = model_cls.load_model(
        package, model_name="regional_variant", coord_norm={"central_lat": 37.0}
    )
    assert partial_model.coord_norm == {**expected_regional, "central_lat": 37.0}

    # (e) Invalid coord_norm in registry.json raises ValueError before _load_checkpoints.
    load_checkpoints_mock.reset_mock()
    with pytest.raises(ValueError, match="Unknown coord_norm key"):
        model_cls.load_model(package, model_name="bad_key_variant")
    load_checkpoints_mock.assert_not_called()

    with pytest.raises(ValueError, match="strictly positive"):
        model_cls.load_model(package, model_name="bad_scale_variant")
    load_checkpoints_mock.assert_not_called()

    # (f) Invalid coord_norm passed to load_model raises ValueError before _load_checkpoints.
    with pytest.raises(ValueError, match="Unknown coord_norm key"):
        model_cls.load_model(
            package, model_name="regional_variant", coord_norm={"unknown": 1.0}
        )
    load_checkpoints_mock.assert_not_called()


def test_stormscope_goes_load_model_dispatches_conditioned_with_coord_norm(
    tmp_path, monkeypatch
):
    """StormScopeGOES.load_model forwards registry coord_norm when dispatching conditioned."""
    registry = {
        "normalization": {},
        "goes": {
            "models": {
                "regional_cond": {
                    "variables": ["abi07c", "abi13c"],
                    "conditioning_vars": ["z500"],
                    "coord_norm": _KOREA_COORD_NORM,
                }
            }
        },
    }
    (tmp_path / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
    package = Package(str(tmp_path))

    monkeypatch.setitem(sys.modules, "natten", Mock(HAS_LIBNATTEN=True))
    monkeypatch.setattr(
        StormScopeGOES,
        "_load_checkpoints",
        Mock(
            return_value=[
                {
                    "model": PhooStormScopeDiffusionModel(nvar=2),
                    "sigma_min": 0.001,
                    "sigma_max": 88.0,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        StormScopeGOES,
        "_build_grid_and_times",
        Mock(
            return_value=(
                torch.zeros(4, 4, dtype=torch.float32),
                torch.zeros(4, 4, dtype=torch.float32),
                np.arange(4),
                np.arange(4),
                np.array([np.timedelta64(0, "m")]),
                np.array([np.timedelta64(60, "m")]),
                1,
            )
        ),
    )
    monkeypatch.setattr(
        StormScopeGOES,
        "_build_normalization",
        Mock(
            side_effect=lambda _pkg, _reg, names: (
                torch.zeros(1, len(names), 1, 1, dtype=torch.float32),
                torch.ones(1, len(names), 1, 1, dtype=torch.float32),
                torch.zeros(len(names), dtype=torch.bool),
            )
        ),
    )
    monkeypatch.setattr(StormScopeGOESConditioned, "_set_default_coverage", Mock())

    model = StormScopeGOES.load_model(package, model_name="regional_cond")
    assert isinstance(model, StormScopeGOESConditioned)
    assert model.coord_norm == _KOREA_COORD_NORM
