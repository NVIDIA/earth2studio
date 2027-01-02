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

import pathlib
import shutil

import numpy as np
import pytest

from earth2studio.data import MRMS


@pytest.mark.live(timeout=60)
@pytest.mark.parametrize("cache", [True, False])
def test_mrms_cache(cache):
    time = np.array([np.datetime64("2024-07-01T00:00:00")])
    ds = MRMS(cache=cache, max_offset_minutes=10)
    data = ds(time, ["refc"])
    assert data.shape[:2] == (1, 1)
    assert "lat" in data.dims and "lon" in data.dims
    assert pathlib.Path(ds.cache).is_dir() == cache

    data = ds(time, "refc")
    assert data.shape[:2] == (1, 1)
    assert "lat" in data.dims and "lon" in data.dims

    try:
        shutil.rmtree(ds.cache)
    except FileNotFoundError:
        pass
