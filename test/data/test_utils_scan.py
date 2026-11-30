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

import numpy as np
import pytest

from earth2studio.data.jpss_atms import _fov_to_scan_angle
from earth2studio.data.jpss_cris import _nominal_cris_scan_angle
from earth2studio.data.utils_scan import nominal_scan_angle


@pytest.mark.parametrize(
    "sensor,positions,expected",
    [
        ("atms", [1, 48, 49, 96], [-52.725, -0.555, 0.555, 52.725]),
        ("amsua", [1, 15, 16, 30], [-145 / 3, -5 / 3, 5 / 3, 145 / 3]),
        ("mhs", [1, 45, 46, 90], [-445 / 9, -5 / 9, 5 / 9, 445 / 9]),
        ("amsub", [1, 45, 46, 90], [-48.95, -0.55, 0.55, 48.95]),
        ("airs", [1, 45, 46, 90], [-48.9, -0.5, 0.6, 49.0]),
        (
            "iasi",
            [1, 2, 3, 4, 57, 59, 61, 63, 117, 119],
            [
                -47.705,
                -47.705,
                -48.955,
                -48.955,
                -1.029,
                -2.279,
                2.305,
                1.055,
                48.981,
                47.731,
            ],
        ),
        ("avhrr", [1, 1024, 1025, 2048], [-55.37135, -0.02705, 0.02705, 55.37135]),
    ],
)
def test_nominal_scan_geometry(sensor, positions, expected):
    # Independent reference values: GSI defaults / AVHRR/3 product specification.
    np.testing.assert_allclose(
        nominal_scan_angle(sensor, positions), expected, atol=1e-10
    )
    invalid = np.array([np.nan, np.inf, -1, 0, 1.5, 10000])
    assert np.isnan(nominal_scan_angle(sensor, invalid)).all()


def test_scan_geometry_matches_existing_jpss_sources():
    positions = np.arange(1, 97)
    np.testing.assert_allclose(
        nominal_scan_angle("atms", positions), _fov_to_scan_angle(positions), atol=1e-12
    )
    fors = np.repeat(np.arange(1, 31), 9)
    detectors = np.tile(np.arange(1, 10), 30)
    np.testing.assert_array_equal(
        nominal_scan_angle("cris", fors, detectors),
        _nominal_cris_scan_angle(fors, detectors),
    )


def test_cris_missing_or_invalid_detector_is_not_nadir():
    positions = np.array([1, 1, 1, 1, 1, 1, 31, np.nan])
    detectors = np.array([5, np.nan, 0, 10, 1.5, np.inf, 5, 5])
    angles = nominal_scan_angle("cris", positions, detectors)
    assert angles[0] == pytest.approx(-48.33)
    assert np.isnan(angles[1:]).all()
    assert np.isnan(nominal_scan_angle("cris", positions)).all()
    with pytest.raises(ValueError, match="Unsupported"):
        nominal_scan_angle("unknown", positions)


def test_scan_geometry_preserves_broadcast_shape():
    angles = nominal_scan_angle("cris", np.array([[1], [30]]), np.array([1, 5, 9]))
    assert angles.shape == (2, 3)
    np.testing.assert_allclose(angles[:, 1], [-48.33, 48.3299], atol=4e-6)
