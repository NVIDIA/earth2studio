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
import xarray as xr

import earth2studio.utils.time_statistics as e2s


@pytest.mark.parametrize(
    "duration",
    [
        np.timedelta64(200000, "D"),
        np.timedelta64(-200000, "D"),
        np.timedelta64(1001, "ps"),
        np.timedelta64(-1001, "ps"),
    ],
)
def test_format_duration_rejects_lossy_nanosecond_conversion(duration):
    with pytest.raises(ValueError, match="exactly representable in nanoseconds"):
        e2s.format_duration(duration)


@pytest.mark.parametrize(
    "duration, message",
    [
        (np.timedelta64("NaT", "ns"), "NaT"),
        (np.timedelta64(1, "M"), "Calendar"),
        (np.timedelta64(1, "Y"), "Calendar"),
    ],
)
def test_format_duration_rejects_invalid_duration(duration, message):
    with pytest.raises(ValueError, match=message):
        e2s.format_duration(duration)


@pytest.mark.parametrize(
    "duration, expected",
    [
        (np.timedelta64(1000, "ps"), "+1ns"),
        (np.timedelta64(-1000, "ps"), "-1ns"),
        (np.timedelta64(100000, "D"), "+2400000h"),
        (np.timedelta64(0, "ns"), "0h"),
    ],
)
def test_format_duration_preserves_exact_values(duration, expected):
    assert e2s.format_duration(duration, signed=True) == expected


def test_time_statistic_rejects_fractional_nanosecond_cadence():
    with pytest.raises(ValueError, match="exactly representable in nanoseconds"):
        e2s.source_lead_times(
            "mean:4ns", np.timedelta64(4, "ns"), np.timedelta64(1500, "ps")
        )


def test_time_statistic_declarations():
    assert e2s.time_statistic_metadata("mean:24h") == {
        "modifier": "mean:24h",
        "method": "mean",
        "window": np.timedelta64(24, "h"),
        "start_offset": np.timedelta64(-24, "h"),
        "end_offset": np.timedelta64(0, "h"),
        "closed": "right",
    }
    assert e2s.time_statistic_metadata("max:-12h:+12h")["modifier"] == ("max:-12h:+12h")
    assert e2s.time_statistic_metadata("sum:1week")["window"] == np.timedelta64(7, "D")
    assert e2s.time_statistic_metadata("mean:30days")["window"] == np.timedelta64(
        30, "D"
    )

    for modifier, message in (
        ("median:24h", "Unknown"),
        ("mean:0h", "positive"),
        ("mean:12h:-12h", "after"),
        ("mean", "must be"),
        ("mean:1fortnight", "Unsupported"),
    ):
        with pytest.raises(ValueError, match=message):
            e2s.time_statistic_metadata(modifier)


def test_time_statistic_source_coordinates():
    valid_time = np.datetime64("2026-08-28T06:00")
    delta_t = np.timedelta64(6, "h")
    np.testing.assert_array_equal(
        e2s.source_times("mean:24h", valid_time, delta_t),
        # Right-closed (T - 24h, T]: the window ending at T includes T
        np.arange(
            np.datetime64("2026-08-27T12:00"),
            valid_time + delta_t,
            np.timedelta64(6, "h"),
        ),
    )
    np.testing.assert_array_equal(
        e2s.source_lead_times("mean:24h", np.timedelta64(6, "h"), delta_t),
        np.array([-12, -6, 0, 6], dtype="timedelta64[h]"),
    )
    assert e2s.source_times(
        "mean:24h",
        np.array([valid_time, valid_time + np.timedelta64(6, "h")]),
        delta_t,
    ).shape == (2, 4)
    assert e2s.source_times(
        "mean:30days", valid_time, np.timedelta64(1, "D")
    ).shape == (30,)

    for invalid_delta, message in (
        (np.timedelta64(0, "h"), "positive"),
        (np.timedelta64(5, "h"), "divisible"),
    ):
        with pytest.raises(ValueError, match=message):
            e2s.source_times("mean:24h", valid_time, invalid_delta)
    with pytest.raises(TypeError, match="numpy.timedelta64"):
        e2s.source_times("mean:24h", valid_time, "6h")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="datetime"):
        e2s.source_times("mean:24h", [0], delta_t)
    with pytest.raises(TypeError, match="timedelta"):
        e2s.source_lead_times("mean:24h", [0], delta_t)


@pytest.mark.parametrize(
    "unit", ["mo", "mon", "month", "months", "M", "Y", "y", "year", "years"]
)
def test_calendar_duration_strings_rejected(unit: str) -> None:
    for modifier in (f"mean:1{unit}", f"mean:0h:1{unit}"):
        with pytest.raises(ValueError, match="Unsupported|Calendar"):
            e2s.time_statistic_metadata(modifier)


@pytest.mark.parametrize("unit", ["M", "Y"])
def test_calendar_cadence_rejected(unit: str) -> None:
    with pytest.raises(ValueError, match="Calendar"):
        e2s.source_times(
            "mean:30days", np.datetime64("2026-01-01"), np.timedelta64(1, unit)
        )


@pytest.mark.parametrize(
    ("method", "expected"),
    (
        ("mean", [2.0, 5.0]),
        ("sum", [6.0, 15.0]),
        ("min", [1.0, 4.0]),
        ("max", [3.0, 6.0]),
    ),
)
def test_time_statistic_block_reductions(method, expected):
    target = np.datetime64("2026-08-28T03:00")
    delta_t = np.timedelta64(1, "h")
    # Samples T-3h ... T+1h; the 3h window (T-3h, T] excludes both sentinels
    times = np.arange(target - np.timedelta64(3, "h"), target + 2 * delta_t, delta_t)
    array = xr.DataArray(
        [[99.0, 99.0], [1.0, 4.0], [2.0, 5.0], [3.0, 6.0], [99.0, 99.0]],
        dims=("time", "variable"),
        coords={"time": times, "variable": ["u10m", "v10m"]},
        attrs={"units": "m/s"},
    )
    result = e2s.apply_time_statistic(
        array, f"{method}:3h", target=target, delta_t=delta_t
    )
    np.testing.assert_array_equal(result, expected)
    assert result.attrs == array.attrs

    with pytest.raises(ValueError, match="not present"):
        e2s.apply_time_statistic(array, f"{method}:3h", target, delta_t, "lead_time")


@pytest.mark.parametrize("method", ("mean", "sum", "min", "max"))
def test_time_statistic_missing_samples(method):
    """Reductions propagate NaN: a window holding a missing sample is NaN."""
    target = np.datetime64("2026-08-28T04:00")
    delta_t = np.timedelta64(1, "h")
    times = np.arange(target - np.timedelta64(3, "h"), target + delta_t, delta_t)
    array = xr.DataArray(
        [[1.0, np.nan], [1.0, np.nan], [1.0, np.nan], [np.nan, np.nan]],
        dims=("time", "variable"),
        coords={"time": times, "variable": ["partial", "missing"]},
    )
    result = e2s.apply_time_statistic(array, f"{method}:4h", target, delta_t)
    np.testing.assert_array_equal(result, [np.nan, np.nan])
    np.testing.assert_array_equal(
        e2s.reduce_samples(f"{method}:4h", array.values), [np.nan, np.nan]
    )
    with pytest.raises(ValueError, match="Unknown"):
        e2s.time_statistic_metadata(f"nan{method}:4h")


def test_time_statistic_window_validation():
    target = np.datetime64("2026-08-28T03:00")
    delta_t = np.timedelta64(1, "h")
    array = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims="valid_time",
        coords={
            "valid_time": np.arange(
                target - np.timedelta64(2, "h"), target + delta_t, delta_t
            )
        },
    )
    assert e2s.apply_time_statistic(array, "sum:3h", target, delta_t, "valid_time") == 6

    with pytest.raises(ValueError, match="missing required"):
        e2s.apply_time_statistic(
            array.drop_sel(valid_time=array.valid_time.values[1]),
            "sum:3h",
            target,
            delta_t,
            "valid_time",
        )
    with pytest.raises(ValueError, match="contains duplicates"):
        e2s.apply_time_statistic(
            xr.concat([array, array.isel(valid_time=[0])], "valid_time"),
            "sum:3h",
            target,
            delta_t,
            "valid_time",
        )
    with pytest.raises(TypeError, match="datetime or timedelta"):
        e2s.apply_time_statistic(
            xr.DataArray([1, 2], dims="step", coords={"step": [0, 1]}),
            "sum:2h",
            2,
            delta_t,
            "step",
        )


def test_custom_time_statistic_and_dimension_inference():
    def value_range(data, dimension):
        return data.max(dim=dimension) - data.min(dim=dimension)

    e2s.register_time_statistic("range", value_range)
    try:
        assert "range" in e2s.list_time_statistics()
        array = xr.DataArray(
            np.arange(6).reshape(2, 3),
            dims=("time", "lead_time"),
            coords={"lead_time": np.arange(3).astype("timedelta64[h]")},
        )
        np.testing.assert_array_equal(
            e2s.apply_time_statistic(
                array,
                "range:3h",
                np.timedelta64(2, "h"),
                np.timedelta64(1, "h"),
            ),
            [2, 2],
        )
    finally:
        e2s._TIME_STATISTICS.pop("range", None)
    with pytest.raises(ValueError, match="no 'time'"):
        e2s.apply_time_statistic(
            xr.DataArray([1, 2], dims="sample"),
            "mean:2h",
            np.datetime64("2026-08-28"),
            np.timedelta64(1, "h"),
        )


@pytest.mark.parametrize(
    "label, method, window, delta_t, expected",
    [
        ("t2m", "mean", "7d", 24, "t2m:mean:168h"),
        ("t2m:mean:-1h:23h", "mean", "30days", 24, "t2m:mean:-697h:+23h"),
        ("tp:mean:0h:24h", "mean", np.timedelta64(2, "D"), 24, "tp:mean:-24h:+24h"),
        ("tp06:sum:6h", "SUM", "24h", 6, "tp06:sum:24h"),
        ("t2m", "mean", "36h", 6, "t2m:mean:36h"),
        ("t2m:max:6h", "max", "6h", 6, "t2m:max:6h"),
    ],
)
def test_compose_time_statistic(label, method, window, delta_t, expected):
    composed = e2s.compose_time_statistic(
        label, method, window, np.timedelta64(delta_t, "h")
    )
    assert composed == expected
    # The composed label is itself a valid declaration.
    e2s.time_statistic_metadata(composed.partition(":")[2])


@pytest.mark.parametrize(
    "label, method, window, delta_t, error",
    [
        ("t2m", "mode", "24h", 6, "only"),
        ("t2m", "mean", "9h", 6, "positive multiple"),
        ("t2m", "mean", "-12h", 6, "positive multiple"),
        ("var::grib", "mean", "12h", 6, "Raw backend"),
        ("tp:sum:6h", "mean", "24h", 6, "do not compose"),
        ("t2m:mean:12h", "mean", "24h", 6, "do not compose"),
    ],
)
def test_compose_time_statistic_rejects(label, method, window, delta_t, error):
    with pytest.raises(ValueError, match=error):
        e2s.compose_time_statistic(label, method, window, np.timedelta64(delta_t, "h"))
