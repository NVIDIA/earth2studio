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

from earth2studio.utils.type import LeadTimeArray, TimeArray, TimeTolerance

# Bounds of the datetime64[ns] representable range.
_NS_TIME_MIN = np.datetime64("1678-01-01T00:00:00", "s")
_NS_TIME_MAX = np.datetime64("2262-01-01T00:00:00", "s")


def normalize_time_precision(time: np.ndarray) -> np.ndarray:
    """Cast a datetime64 array to nanosecond precision when representable.

    Nanosecond precision is the Earth2Studio default, since it preserves the
    sub-second resolution some observation data sources carry. Times outside the
    ``datetime64[ns]`` range would wrap to unrelated dates if cast, so the
    array's own precision is kept instead.

    Parameters
    ----------
    time : np.ndarray
        Numpy datetime64 array

    Returns
    -------
    np.ndarray
        The array as ``datetime64[ns]`` when representable, otherwise unchanged
    """
    valid = ~np.isnat(time)
    if time.size == 0 or np.all(
        (time[valid] >= _NS_TIME_MIN) & (time[valid] <= _NS_TIME_MAX)
    ):
        return time.astype("datetime64[ns]")
    return time


def timearray_to_datetime(time: TimeArray) -> list[datetime]:
    """Simple converter from numpy datetime64 array into a list of datetimes.

    Parameters
    ----------
    time : TimeArray
        Numpy datetime64 array

    Returns
    -------
    list[datetime]
        Naive UTC datetimes with sub-microsecond precision discarded.

    Raises
    ------
    ValueError
        If a timestamp is NaT or outside the range of Python datetime.
    """
    # Avoid platform timestamp limits and rounding through float seconds.
    # Formatting at microsecond precision also avoids overflowing a unit cast
    # near the lower datetime64[ns] bound.
    return [
        datetime.fromisoformat(np.datetime_as_string(date, unit="us")) for date in time
    ]


def leadtimearray_to_timedelta(lead_time: LeadTimeArray) -> list[timedelta]:
    """Simple converter from numpy timedelta64 array into a list of timedeltas

    Parameters
    ----------
    lead_time : TimeArray
        Numpy timedelta64 array

    Returns
    -------
    list[timedelta]
        List of timedelta object
    """
    # microsecond is smallest unit python timedelta supports
    return [
        timedelta(microseconds=int(time.astype("timedelta64[us]").astype(int)))
        for time in lead_time
    ]


def to_time_array(time: list[str] | list[datetime] | TimeArray) -> TimeArray:
    """A general converter for various time iterables into a numpy datetime64 array

    Parameters
    ----------
    time : list[str] | list[datetime] | TimeArray
        Time object iterable

    Returns
    -------
    TimeArray
        Numpy array of datetimes

    Raises
    ------
    TypeError
        If element in iterable is not a value time object
    """
    output = []

    for ts in time:
        if isinstance(ts, datetime):
            output.append(np.datetime64(ts))
        elif isinstance(ts, str):
            output.append(np.datetime64(ts))
        elif isinstance(ts, np.datetime64):
            output.append(ts)
        else:
            raise TypeError(
                f"Invalid time data type provided {ts}, should be datetime, string or np.datetime64"
            )

    return normalize_time_precision(np.array(output))


def normalize_time_tolerance(
    tolerance: TimeTolerance,
) -> tuple[np.timedelta64, np.timedelta64]:
    """Normalize a TimeTolerance to a tuple of (lower_bound, upper_bound) as np.timedelta64.

    Parameters
    ----------
    tolerance : TimeTolerance
        Time tolerance value. Can be:
        - A nonnegative timedelta or np.timedelta64 (symmetric +/- bounds)
        - A tuple of (timedelta, timedelta) or (np.timedelta64, np.timedelta64)
          (interpreted as (lower_bound, upper_bound))

    Returns
    -------
    tuple[np.timedelta64, np.timedelta64]
        Tuple of (lower_bound, upper_bound) as np.timedelta64 values.
        For a single tolerance value, returns (-tolerance, +tolerance).
        For a tuple, returns the normalized bounds.

    Examples
    --------
    >>> normalize_time_tolerance(np.timedelta64(1, "h"))
    (numpy.timedelta64(-3600,'s'), numpy.timedelta64(3600,'s'))

    >>> normalize_time_tolerance((np.timedelta64(-2, "h"), np.timedelta64(3, "h")))
    (numpy.timedelta64(-7200,'s'), numpy.timedelta64(10800,'s'))
    """
    # Handle single value (symmetric tolerance)
    if isinstance(tolerance, (timedelta, np.timedelta64)):
        # Check Python durations before conversion, which may overflow int64.
        if isinstance(tolerance, timedelta) and tolerance < timedelta(0):
            raise ValueError("Symmetric time tolerance must be nonnegative and not NaT")
        tol = np.timedelta64(tolerance)
        # Check the sign in the original unit (including unitless zero).
        if np.isnat(tol) or tol.astype(np.int64) < 0:
            raise ValueError("Symmetric time tolerance must be nonnegative and not NaT")
        return (-tol, tol)

    # Handle tuple
    if isinstance(tolerance, tuple):
        if len(tolerance) != 2:
            raise ValueError(
                f"TimeTolerance tuple must have 2 elements, got {len(tolerance)}"
            )

        lower, upper = tolerance

        # Convert both to np.timedelta64
        lower_td = np.timedelta64(lower)
        upper_td = np.timedelta64(upper)

        if np.isnat(lower_td) or np.isnat(upper_td):
            raise ValueError("TimeTolerance bounds must not be NaT")

        # Ensure lower <= upper
        if lower_td > upper_td:
            raise ValueError(
                f"TimeTolerance tuple must have lower_bound <= upper_bound, "
                f"got ({lower_td}, {upper_td})"
            )

        return (lower_td, upper_td)

    raise TypeError(
        f"TimeTolerance must be timedelta, np.timedelta64, or tuple of 2, "
        f"got {type(tolerance)}"
    )
