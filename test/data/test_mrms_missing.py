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

from datetime import datetime

import numpy as np
import pytest

from earth2studio.data import MRMS


@pytest.mark.live(timeout=120)
def test_mrms_corrupted_nearest_file_fallback():
    # The refc_base GRIB at this timestamp is truncated in the NOAA bucket.
    t_corrupted = datetime(2021, 1, 14, 23, 59, 57)
    ds_tight = MRMS(cache=False, max_offset_minutes=0.1)
    with pytest.raises(RuntimeError, match="All MRMS fetches failed"):
        ds_tight([t_corrupted], "refc_base")

    ds = MRMS(cache=False, max_offset_minutes=10)
    data = ds([t_corrupted], "refc_base")
    assert data.shape[:2] == (1, 1)
    assert "lat" in data.dims and "lon" in data.dims
    assert not np.isnan(data.isel(time=0).values).all()
    assert "actual_time_refc_base" in data.coords
    assert data.coords["actual_time_refc_base"].values != np.datetime64(
        "1970-01-01T00:00:00"
    )


@pytest.mark.live(timeout=60)
def test_mrms_partial_missing_time_nan_fill():
    t_valid = datetime(2025, 11, 7, 0, 0, 35)
    t_missing = datetime(2025, 11, 7, 0, 1, 10)
    ds = MRMS(cache=False, max_offset_minutes=0.1)
    data = ds([t_valid, t_missing], "refc")
    assert data.shape[:2] == (2, 1)
    assert "lat" in data.dims and "lon" in data.dims
    assert not np.isnan(data.isel(time=0).values).all()
    assert np.isnan(data.isel(time=1).values).all()
