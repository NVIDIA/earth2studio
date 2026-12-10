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

"""Bounded live WIS2 fetch and optional HealDA observation-ingestion check.

Run with the data extra installed; --healda also needs da-healda-v2. Choose a
recent report time and producer topic within Global Replay's rolling retention.
Publication offsets are relative to the requested report time, in minutes.
For example (replace the date as the feed rolls forward)::

    uv run python scripts/wis2_sanity_check.py \
        --time 2026-12-09T18:00:00 \
        --topic origin/a/wis2/ma-marocmeteo/data/core/weather/surface-based-observations/synop \
        --publication-offsets 66 67 --healda

The check prints schemas, counts and sample rows; it raises on empty output,
schema mismatch or empty HealDA ingestion. It does not load model weights.
"""

import argparse
import asyncio

import numpy as np
import pandas as pd
import pyarrow as pa

from earth2studio.data import WIS2ObsConv, fetch_dataframe
from earth2studio.data.utils_ncep import _NCEP_PREPBUFR_WIDE_SCHEMA

VARIABLES = ["u", "v", "q", "t", "pres"]


def main() -> None:
    """Fetch a producer-scoped window and validate its observation contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", required=True, help="UTC report time (ISO 8601)")
    parser.add_argument("--topic", required=True, help="Producer-specific topic prefix")
    parser.add_argument(
        "--publication-offsets",
        nargs=2,
        type=int,
        default=(0, 120),
        metavar=("START_MIN", "END_MIN"),
        help="Publication search offsets from report time (default: 0 120 minutes)",
    )
    parser.add_argument(
        "--healda", action="store_true", help="Also run the real HealDA adapter/loader"
    )
    args = parser.parse_args()
    time = pd.Timestamp(args.time)
    if time.tzinfo is not None:
        time = time.tz_convert("UTC").tz_localize(None)
    if args.healda and time != time.floor("6h"):
        parser.error("--healda requires a six-hour-aligned analysis time")
    offsets = args.publication_offsets
    if offsets[0] > offsets[1]:
        parser.error("publication offsets must be ordered")
    settings = dict(
        topic=args.topic,
        time_tolerance=np.timedelta64(0, "m"),
        publication_tolerance=tuple(np.timedelta64(v, "m") for v in offsets),
        as_of=pd.Timestamp.now(tz="UTC").to_pydatetime(),
        verbose=False,
        async_workers=2,
        async_timeout=120,
        index_timeout=30,
        retries=1,
        max_pages=4,
        errors="raise",
    )
    print(f"Report time: {time}; topic: {args.topic}")
    print(f"Publication offsets: {offsets} minutes")
    times = np.array([time.to_datetime64()], dtype="datetime64[ns]")
    variables = np.array(VARIABLES)
    wide = fetch_dataframe(WIS2ObsConv(**settings), times, variables)
    if wide.empty:
        raise RuntimeError("No decoded observations; check report time/topic/retention")
    actual = pa.schema(
        [(name, dtype.pyarrow_dtype) for name, dtype in wide.dtypes.items()]
    )
    if not actual.equals(_NCEP_PREPBUFR_WIDE_SCHEMA):
        raise AssertionError(f"Unexpected wide schema:\n{actual}")
    print(f"\nWide rows: {len(wide)}; stations: {wide.station.nunique()}")
    print(wide.dtypes.to_string())
    counts = {v: int(wide[f"observation_{v}"].notna().sum()) for v in VARIABLES}
    print(f"\nNon-null observations: {counts}")
    print(f"Rows with pressure: {wide.pres.notna().sum()}")
    columns = ["station", "time", "type", "pres", "elev"] + [
        f"observation_{v}" for v in VARIABLES
    ]
    print(wide[columns].head(10).to_string(index=False))

    long = fetch_dataframe(WIS2ObsConv(layout="long", **settings), times, variables)
    actual = pa.schema(
        [(name, dtype.pyarrow_dtype) for name, dtype in long.dtypes.items()]
    )
    if not actual.equals(WIS2ObsConv.SCHEMA):
        raise AssertionError(f"Unexpected long schema:\n{actual}")
    if any(int((long.variable == v).sum()) != counts[v] for v in VARIABLES):
        raise AssertionError("Wide and long observation counts disagree")
    print(f"\nLong rows: {len(long)}; wide/long schemas and counts agree")

    if args.healda:
        from healda.observations.adapters.e2s_nnja import analysis_tables
        from healda.observations.loaders.nnja_conventional import NNJAConvLoader

        tables = analysis_tables(prepbufr=wide, ir_channels=None)["prepbufr_tables"]
        loader = NNJAConvLoader(
            normalize=False,
            include_gpsro=False,
            obs_context_hours=(-45, 3),
            prepbufr_table_source=tables,
        )
        result = asyncio.run(
            loader.sel_time(pd.DatetimeIndex(wide.attrs["request_time"]))
        )
        observations = result["obs_v2"][0].to_pandas()
        if observations.empty:
            raise RuntimeError("HealDA retained no observations")
        print(f"\nHealDA loader retained {len(observations)} observations")
        print(observations.head(10).to_string(index=False))
    print("\nSanity check passed")


if __name__ == "__main__":
    main()
