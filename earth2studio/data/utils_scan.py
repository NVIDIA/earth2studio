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

"""Nominal signed instrument look angles from native footprint indices."""

import numpy as np

# GSI instrument defaults, without experiment-specific scaninfo overrides:
# https://github.com/NOAA-EMC/GSI/blob/860d13740352004fca0136a8c3d0ac9dea30e0da/src/gsi/radinfo.f90#L1567-L1627
_LINEAR_GEOMETRY = {
    "atms": (-52.725, 1.11, 96),
    "amsua": (-48.0 - 1.0 / 3.0, 3.0 + 1.0 / 3.0, 30),
    "amsub": (-48.95, 1.1, 90),
    "mhs": (-445.0 / 9.0, 10.0 / 9.0, 90),
    "airs": (-48.9, 1.1, 90),
    # AVHRR/3 L1 PGS, Table 2: 2048 pixels, 0.0541 degree sampling interval.
    # https://user.eumetsat.int/s3/eup-strapi-media/pdf_ten_990004_eps_avhrr1_pgs_194a06daf0.pdf
    "avhrr": (-1023.5 * 0.0541, 0.0541, 2048),
}


def nominal_scan_angle(
    sensor: str, position: np.ndarray, detector: np.ndarray | None = None
) -> np.ndarray:
    """Return signed nominal look angles in degrees, or NaN for unknown geometry.

    ``position`` is one-based: microwave/AIRS FOV, IASI's 1--120 composite
    FOV (30 fields of regard x 4 detectors), CrIS FOR (1--30), or AVHRR's
    native 1--2048 pixel. CrIS also requires its 1--9 ``detector`` index.
    The sign follows GSI: negative toward the start of the Earth-view scan.
    Missing, fractional, or out-of-range indices have no defined angle.
    """
    position = np.asarray(position, dtype=np.float64)
    count = {"iasi": 120, "cris": 30}.get(sensor)
    if count is None:
        if sensor not in _LINEAR_GEOMETRY:
            raise ValueError(f"Unsupported scan geometry: {sensor}")
        start, step, count = _LINEAR_GEOMETRY[sensor]
    valid = (
        np.isfinite(position)
        & (position == np.floor(position))
        & (position >= 1)
        & (position <= count)
    )
    angle = np.full(position.shape, np.nan, dtype=np.float64)
    if sensor == "cris":
        if detector is not None:
            position, detector = np.broadcast_arrays(
                position, np.asarray(detector, dtype=np.float64)
            )
            valid = (
                valid
                & np.isfinite(detector)
                & (detector == np.floor(detector))
                & (detector >= 1)
                & (detector <= 9)
            )
            angle = np.full(position.shape, np.nan, dtype=np.float64)
            angle[valid] = _nominal_cris_scan_angle(position[valid], detector[valid])
    elif sensor == "iasi":
        # GSI read_iasi.f90: paired detectors lie +/-0.625 degrees from the FOR.
        # https://github.com/NOAA-EMC/GSI/blob/860d13740352004fca0136a8c3d0ac9dea30e0da/src/gsi/read_iasi.f90#L638-L643
        index = position[valid].astype(np.int64) - 1
        offset = np.where(index % 4 < 2, 0.625, -0.625)
        angle[valid] = -48.33 + (index // 4) * 3.334 + offset
    else:
        start, step, _ = _LINEAR_GEOMETRY[sensor]
        angle[valid] = start + (position[valid] - 1.0) * step
    return angle


# Nominal CrIS look-angle geometry. The FOR center advances across the scan,
# while each detector FOV is offset by the rotating 3x3 focal-plane geometry.
# NOAA CrIS SDR ATBD (successor to JPSS document 474-00032):
# https://www.star.nesdis.noaa.gov/jpss/documents/ATBD/D0001-M01-S01-002_JPSS_ATBD_CRIS-SDR_fsr_20180614.pdf
# NCEP GSI implementation and geometry constants:
# https://github.com/NOAA-EMC/GSI/blob/3c1f5fe2fbafd201d5125cfac38056bd7fbc4333/src/gsi/read_cris.f90#L208-L223
_CRIS_SCAN_START_DEG: float = -48.330
_CRIS_SCAN_STEP_DEG: float = 3.3331
_CRIS_FOV_DISTANCE_RAD: np.ndarray = np.asarray(
    [
        2.71510e-2,
        1.91986e-2,
        2.71510e-2,
        1.91986e-2,
        0.0,
        1.91986e-2,
        2.71510e-2,
        1.91986e-2,
        2.71510e-2,
    ],
    dtype=np.float64,
)
_CRIS_FOV_DIRECTION_RAD: np.ndarray = np.asarray(
    [4.77057, 3.98517, 3.19977, 5.55597, 0.0, 2.41437, 0.05818, 0.84358, 1.62897],
    dtype=np.float64,
)


def _nominal_cris_scan_angle(
    field_of_regard: np.ndarray, field_of_view: np.ndarray
) -> np.ndarray:
    """Return the nominal CrIS look angle in degrees for each footprint."""
    field_of_regard = np.asarray(field_of_regard, dtype=np.int64)
    field_of_view = np.asarray(field_of_view, dtype=np.int64)
    if np.any((field_of_regard < 1) | (field_of_regard > 30)):
        raise ValueError("CrIS field_of_regard must be in the range 1--30")
    if np.any((field_of_view < 1) | (field_of_view > 9)):
        raise ValueError("CrIS field_of_view must be in the range 1--9")

    for_offset: np.ndarray = field_of_regard - 1
    fov_offset: np.ndarray = field_of_view - 1
    for_rotation = np.deg2rad(for_offset * _CRIS_SCAN_STEP_DEG)
    angle = np.deg2rad(_CRIS_SCAN_START_DEG) + for_rotation
    angle += _CRIS_FOV_DISTANCE_RAD[fov_offset] * np.sin(
        _CRIS_FOV_DIRECTION_RAD[fov_offset] - for_rotation
    )
    return np.rad2deg(angle).astype(np.float32)
