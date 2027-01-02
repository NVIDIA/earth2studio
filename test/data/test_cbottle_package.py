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
import importlib.util

import numpy as np
import pytest

pytest.importorskip("cbottle")
pytest.importorskip("earth2grid")

from earth2studio.data import CBottle3D


@pytest.mark.package
@pytest.mark.live(timeout=60)
@pytest.mark.parametrize("time", [datetime.datetime(year=2000, month=12, day=31)])
@pytest.mark.parametrize("variable", [["sic", "u10m", "t2m"]])
@pytest.mark.parametrize("device", ["cuda:0"])
def test_cbottle_package(time, variable, device):
    # Test the cached model package
    package = CBottle3D.load_default_package()
    ds = CBottle3D.load_model(package, seed=0).to(device)

    data = ds(time, variable)
    shape = data.shape

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(time, datetime.datetime):
        time = [time]

    assert shape[0] == len(time)
    assert shape[1] == len(variable)
    assert shape[2] == 721
    assert shape[3] == 1440
    assert np.array_equal(data.coords["variable"].values, np.array(variable))
    assert not np.isnan(data.values).any()
    # Check physical ranges
    assert (data.sel(variable="sic").values >= -0.1).all() and (
        data.sel(variable="sic").values <= 1.1
    ).all()
    assert (data.sel(variable="u10m").values >= -40).all() and (
        data.sel(variable="u10m").values <= 40
    ).all()
    assert (data.sel(variable="t2m").values >= 184).all() and (
        data.sel(variable="t2m").values <= 330
    ).all()


@pytest.mark.package
@pytest.mark.live(timeout=60)
@pytest.mark.parametrize("time", [datetime.datetime(year=2000, month=12, day=31)])
@pytest.mark.parametrize("variable", [["sic", "u10m", "t2m"]])
@pytest.mark.skipif(
    importlib.util.find_spec("apex") is not None,
    reason="Test requires apex.contrib.group_norm to not be installed",
)
def test_cbottle_package_cpu(time, variable):
    package = CBottle3D.load_default_package()
    ds = CBottle3D.load_model(package)
    ds.sampler_steps = 2  # Speed up sampler for testing

    data = ds(time, variable)
    shape = data.shape

    if isinstance(variable, str):
        variable = [variable]

    if isinstance(time, datetime.datetime):
        time = [time]

    assert shape[0] == len(time)
    assert shape[1] == len(variable)
    assert shape[2] == 721
    assert shape[3] == 1440
