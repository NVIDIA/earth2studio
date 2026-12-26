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
from collections import OrderedDict

import numpy as np
import pytest
import torch
import xarray as xr

import earth2studio.run as run
from earth2studio.data import Constant, Random
from earth2studio.io import XarrayBackend
from earth2studio.models.batch import batch_func
from earth2studio.models.px.persistence import Persistence
from earth2studio.perturbation import (
    Brown,
    Gaussian,
    HemisphericCentredBredVector,
)
from earth2studio.utils.coords import coord_array, coord_array_like
from earth2studio.utils.cupy import from_torch


def test_breeding_casts_source_to_model_dtype():
    class FloatModel(Persistence):
        def __call__(self, x):
            assert x.dtype == np.float32
            return super().__call__(x)

    model = FloatModel(
        np.array(["z500"]),
        OrderedDict(lat=np.linspace(90, -90, 16), lon=np.arange(16)),
    )
    # Constant, like GFS, supplies double-precision fields.
    source = Constant(OrderedDict(lat=np.linspace(90, -90, 16), lon=np.arange(16)))
    perturbation = HemisphericCentredBredVector(
        model=model,
        data=source,
        integration_steps=1,
        seeding_perturbation_method=Gaussian(),
    )
    result = next(
        perturbation.create_generator(
            np.array([np.datetime64("2024-09-24T12")]), 2, torch.device("cpu")
        )
    )
    assert result.dtype == torch.float32


# Fake PX model
@pytest.fixture
def model():
    class FooModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.Tensor([0.1]))
            self.index = 0
            self._input_coords = None

        def input_coords(self):
            return self._input_coords

        def output_coords(self, input_coords):
            return coord_array_like(
                input_coords, {"lead_time": np.array([np.timedelta64(1, "s")])}
            )

        @batch_func()
        def forward(self, x):
            self.index += 1
            return x * self.scale.item()

    return FooModel()


@pytest.mark.parametrize(
    "time",
    [
        datetime.datetime(year=1971, month=6, day=1, hour=6),
        datetime.datetime(year=2021, month=11, day=23, hour=12),
    ],
)
@pytest.mark.parametrize("variable", [["tcwv"], ["tp", "u200", "z500"]])
@pytest.mark.parametrize(
    "amplitude,steps,batch",
    [[1.0, 5, 2], [2.0, 3, 4], [0.3, 2, 2]],
)
@pytest.mark.parametrize(
    "seeding_perturbation_method",
    [Brown(), Gaussian()],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="cuda missing"
            ),
        ),
    ],
)
def test_hem_centered_bred(
    model, time, variable, amplitude, steps, batch, seeding_perturbation_method, device
):
    if amplitude > 1.0:
        amplitude = torch.Tensor([amplitude] * len(variable))[:, None, None]

    # Domain coordinates
    dc = OrderedDict(
        [
            ("lat", np.arange(16)),
            ("lon", np.arange(16)),
        ]
    )
    fc = OrderedDict(
        [
            ("batch", np.empty(0)),
            ("lead_time", np.array([np.timedelta64(0, "h")])),
            ("variable", np.array(variable)),
        ]
    )
    fc.update(dc)
    model._input_coords = coord_array(tuple(fc), fc, dynamic=("batch",))
    model = model.to(device)
    model.index = 0

    # Initialize Data Source and input tensor
    data_source = Random(dc)
    x = torch.randn(batch, 1, 1, len(variable), 16, 16).to(device)
    coords = OrderedDict(
        [
            ("ensemble", np.arange(batch)),
            ("time", np.array([time])),
            ("lead_time", np.array([np.timedelta64(0, "h")])),
            ("variable", np.array(variable)),
        ]
    )
    coords.update(dc)

    prtb = HemisphericCentredBredVector(
        model=model,
        data=data_source,
        seeding_perturbation_method=seeding_perturbation_method,
        noise_amplitude=amplitude,
        integration_steps=steps,
    )
    xda = from_torch(x, coords, attrs={"a": 1})
    xout_da = prtb(xda)
    assert xout_da.dims == xda.dims
    assert xout_da.attrs == xda.attrs
    assert xout_da.e2s.is_cupy == (device != "cpu")
    xout = xout_da.e2s.to_torch()[0]
    dx = xout - x

    # Don't have a good statistical test for this at the moment
    assert dx.shape == x.shape
    assert dx.device == x.device
    assert (
        model.index == steps * 2
    )  # x2 here because model forward twice each bred step

    # Validate that the clip variables are non-negative
    for var in range(len(variable)):
        if variable[var] == "tcwv" or variable[var] == "tp":
            assert (xout[:, :, :, var, :, :] >= 0).all()
        else:
            assert not (xout[:, :, :, var, :, :] >= 0).all()

    # Test data source which needs a map_coords
    dc_diff = OrderedDict(
        [
            ("lat", np.arange(20)),
            ("lon", np.arange(20)),
        ]
    )
    data_source = Random(dc_diff)
    prtb = HemisphericCentredBredVector(
        model=model,
        data=data_source,
        seeding_perturbation_method=seeding_perturbation_method,
        noise_amplitude=amplitude,
        integration_steps=steps,
    )
    xout = prtb(xda).e2s.to_torch()[0]
    # Don't have a good statistical test for this at the moment
    assert xout.shape == x.shape
    assert xout.device == x.device


@pytest.mark.parametrize(
    "steps",
    [2, 5],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="cuda missing"
            ),
        ),
    ],
)
def test_hem_centered_bred_batching(steps, device):
    time = datetime.datetime(year=1971, month=6, day=1, hour=6)
    variable = ["u10m"]
    # Domain coordinates
    dc = OrderedDict(
        [
            ("lat", np.arange(16)),
            ("lon", np.arange(16)),
        ]
    )
    fc = OrderedDict(
        [
            ("batch", np.empty(0)),
            ("lead_time", np.array([np.timedelta64(0, "h")])),
            ("variable", np.array(variable)),
        ]
    )
    fc.update(dc)
    model = Persistence(variable, dc)
    # model._input_coords = fc
    model = model.to(device)

    # Run twice with batch size 1 and two repeated calls give the centered perturbations
    # given a constant data source
    data_source = Constant(dc, 0)
    x = torch.randn(1, 1, 1, len(variable), 16, 16).to(device)
    x2 = torch.randn(1, 1, 1, len(variable), 16, 16).to(device)
    coords = OrderedDict(
        [
            ("ensemble", np.arange(1)),
            ("time", np.array([time])),
            ("lead_time", np.array([np.timedelta64(0, "h")])),
            ("variable", np.array(variable)),
        ]
    )
    coords.update(dc)
    prtb = HemisphericCentredBredVector(
        model=model,
        data=data_source,
        seeding_perturbation_method=Gaussian(seed=42),
        noise_amplitude=1.0,
        integration_steps=steps,
    )
    xout1 = prtb(from_torch(x, coords)).e2s.to_torch()[0]
    xout2 = prtb(from_torch(x, coords)).e2s.to_torch()[0]

    assert torch.allclose(xout1, -xout2)

    # Test that two repeat odd runs is equal to a single even
    # Should be invariant to x input, this uses a data source
    prtb = HemisphericCentredBredVector(
        model=model,
        data=data_source,
        seeding_perturbation_method=Gaussian(seed=42),
        noise_amplitude=1.0,
        integration_steps=steps,
    )
    coords["ensemble"] = np.arange(3)
    xout1a = prtb(from_torch(x.repeat(3, 1, 1, 1, 1, 1), coords)).e2s.to_torch()[0]
    xout1b = prtb(from_torch(x2.repeat(3, 1, 1, 1, 1, 1), coords)).e2s.to_torch()[0]

    prtb = HemisphericCentredBredVector(
        model=model,
        data=data_source,
        seeding_perturbation_method=Gaussian(seed=42),
        noise_amplitude=1.0,
        integration_steps=steps,
    )
    coords["ensemble"] = np.arange(6)
    xout2 = prtb(from_torch(x.repeat(6, 1, 1, 1, 1, 1), coords)).e2s.to_torch()[0]

    # Note that the last two batches are not gaurenteed to be the same here
    # since the batch size 3 run requires two different generators
    assert torch.allclose(torch.cat([xout1a, xout1b])[:4], xout2[:4])


@pytest.mark.parametrize("nensemble,batch_size", [(1, 1), (3, 3), (3, 2), (4, 4)])
def test_hem_centered_bred_new_time(nensemble, batch_size):
    # Reusing one perturbation for a second forecast date must not start any member
    # from the paired member left over from the first date
    dc = OrderedDict(lat=np.linspace(90, -90, 16), lon=np.arange(16))

    def day_of_month(time):
        return (time - time.astype("datetime64[M]")) / np.timedelta64(1, "D") + 1

    class DaySource:
        """Every value is 100 times the day of the month"""

        def __call__(self, time, variable):
            time = np.array(time, dtype="datetime64[ns]")
            data = np.ones((len(time), len(variable), 16, 16), dtype=np.float32)
            data *= 100 * day_of_month(time)[:, None, None, None]
            return xr.DataArray(
                data,
                dims=["time", "variable", "lat", "lon"],
                coords={"time": time, "variable": variable, **dc},
            )

    model = Persistence(["t2m"], dc)
    source = DaySource()
    perturbation = HemisphericCentredBredVector(
        model=model,
        data=source,
        seeding_perturbation_method=Gaussian(),
        noise_amplitude=0.1,
        integration_steps=1,
    )
    for day in (10, 20):
        io = run.ensemble(
            [f"2024-01-{day}"],
            1,
            nensemble,
            model,
            source,
            XarrayBackend(),
            perturbation,
            batch_size=batch_size,
            device=torch.device("cpu"),
            verbose=False,
        )
        members = io.root["t2m"].isel(time=0, lead_time=0).mean(("lat", "lon"))
        np.testing.assert_allclose(members, 100 * day, atol=1)
