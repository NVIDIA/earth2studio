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

from datetime import datetime, timedelta

import numpy as np
import pytest

from earth2studio.data import MRMS


@pytest.mark.live(timeout=60)
@pytest.mark.parametrize("variable", ["refc", ["refc", "refc_base"]])
def test_mrms_fetch(variable):
    time = [datetime(2020, 10, 31), datetime(2024, 7, 1, 0, 30)]
    ds = MRMS(cache=False, max_offset_minutes=15)
    data = ds(time, variable)
    if isinstance(variable, str):
        variable = [variable]

    assert data.shape[:2] == (len(time), len(variable))
    assert "lat" in data.dims and "lon" in data.dims
    assert "lat" in data.coords and "lon" in data.coords
    assert np.array_equal(data.coords["variable"].values, np.array(variable))
    for v in variable:
        assert f"actual_time_{v}" in data.coords
        assert data.coords[f"actual_time_{v}"].shape[0] == len(time)


@pytest.mark.live(timeout=60)
def test_mrms_time_tolerance():
    request_time = datetime(2024, 7, 1, 0, 0, 17)
    ds = MRMS(cache=False, max_offset_minutes=15)
    data = ds(request_time, "refc")
    resolved = data["actual_time_refc"].isel(time=0).values.astype("datetime64[s]")
    diff = np.abs(resolved - np.datetime64(request_time, "s"))
    assert diff <= np.timedelta64(15, "m")


@pytest.mark.live(timeout=10)
def test_mrms_available():
    assert MRMS.available(datetime(2023, 8, 23, 12), variable="refc")


def test_mrms_invalid_time():
    assert not MRMS.available(np.datetime64("2019-01-01T00:00:00"), variable="refc")
    assert not MRMS.available(datetime.now() + timedelta(days=1), variable="refc")

    with pytest.raises(ValueError):
        ds = MRMS(cache=False)
        ds([datetime(2019, 1, 1)], "refc")
