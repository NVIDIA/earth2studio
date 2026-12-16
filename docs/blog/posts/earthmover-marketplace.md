---
date: 2026-10-05
readtime: 8
categories:
  - Data
tags:
  - Blog
  - Earthmover
  - Arraylake
  - Icechunk
  - ERA5
  - IFS
slug: earthmover-marketplace-data
---

# Access Earthmover Marketplace Data with Earth2Studio

Earth2Studio now provides data sources for reading ERA5 reanalysis and Brightband
ECMWF IFS data directly from the
[Earthmover Marketplace](https://app.earthmover.io/marketplace). The integrations
use Arraylake and Icechunk to select only the requested times and variables, without
requiring a custom download or parsing pipeline.

<!-- more -->

## Marketplace data in an Earth2Studio workflow

The Earthmover Marketplace provides versioned, cloud-native weather and climate
datasets as Arraylake repositories. Earth2Studio currently has dedicated integrations
for three listings:

| Earth2Studio data source | Dataset |
| --- | --- |
| [`EarthmoverERA5`](../../modules/datasources_analysis.md) | [ERA5 0.25° reanalysis](https://app.earthmover.io/marketplace/6a19bcfe9aa6e97720a2fad2) |
| [`EarthmoverBrightbandIFS`](../../modules/datasources_analysis.md) | [Brightband ECMWF IFS 0.25° initial conditions](https://app.earthmover.io/marketplace/697162921880507a6587c31b) |
| [`EarthmoverBrightbandIFS_FX`](../../modules/datasources_forecast.md) | [Brightband ECMWF IFS 0.1° 15-day forecast](https://app.earthmover.io/marketplace/6971be98fc964a0d0fb66e04) |

This list covers Marketplace datasets with dedicated Earth2Studio classes. Other
Marketplace listings are not automatically supported by these integrations.

The underlying chunks remain in the provider's object store. Free listings use direct
subscriptions, while paid listings use filtered subscriptions whose metadata manifests
describe the chunks available to the subscriber. In either case, Arraylake reads data
lazily rather than downloading an entire dataset.

## Get started

### 1. Subscribe

Open the listing linked above, select **Subscribe**, and choose the Arraylake
organization that should receive the read-only subscription repository. A subscription
is required even for free listings.

Repository names vary by listing and do not map directly from the Marketplace URL or
Earth2Studio class name. Retain the provider's default name when possible, and verify
the resulting `organization/repository` path in Arraylake. For example:

- ERA5 commonly uses `<your-org>/era5-subscription`.
- Brightband IFS initial conditions commonly use
  `<your-org>/ecmwf-ifs-initial-conditions-open-subscription`.

### 2. Install and authenticate

Arraylake-backed sources require Python 3.12 through 3.14 and Earth2Studio's optional
data dependencies:

```bash
pip install earth2studio[data]
```

Create an API client in your Arraylake organization settings, then export its token and
your organization name:

```bash
export EARTHMOVER_API_KEY="<your-arraylake-api-key>"
export EARTHMOVER_ORGANIZATION="<your-org-name>"
```

Keep the token secret. `EARTHMOVER_ORGANIZATION` lets Earth2Studio derive the default
subscription repository; you can instead pass `repo="organization/repository"`
explicitly.

### 3. Read ERA5 data

With both environment variables configured, `EarthmoverERA5` can derive the repository
and authenticate automatically:

```python
from datetime import datetime

from earth2studio.data import EarthmoverERA5

source = EarthmoverERA5()
data = source(
    time=datetime(2021, 6, 1),
    variable=["t2m", "u10m", "z500"],
)
```

The result is an `xarray.DataArray` with `time`, `variable`, `lat`, and `lon`
dimensions, ready for postprocessing or use as a model initial state.

### 4. Read recent IFS data

The Brightband repositories retain a rolling 15-day window. Use a recent six-hour
cycle instead of a fixed historical timestamp:

```python
from datetime import UTC, datetime, timedelta

from earth2studio.data import EarthmoverBrightbandIFS

recent_cycle = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)
recent_cycle = recent_cycle.replace(
    hour=6 * (recent_cycle.hour // 6),
    minute=0,
    second=0,
    microsecond=0,
)

source = EarthmoverBrightbandIFS(
    repo="my-org/ecmwf-ifs-initial-conditions-open-subscription"
)
data = source(
    time=recent_cycle,
    variable=["t2m", "z500", "u850"],
)
```

Forecast sources also accept lead times:

```python
import numpy as np

from earth2studio.data import EarthmoverBrightbandIFS_FX

source = EarthmoverBrightbandIFS_FX()
forecast = source(
    time=recent_cycle,
    lead_time=np.array([np.timedelta64(hour, "h") for hour in [0, 6, 12]]),
    variable=["t2m", "u10m"],
)
```

If a recent cycle is still being ingested, select an earlier cycle within the rolling
window. When calling a data source directly, pass `datetime` objects rather than raw
ISO strings.

## Bring your own authenticated client

Applications that already manage Arraylake clients can inject an authenticated
`AsyncClient`:

```python
import os

import arraylake
from earth2studio.data import EarthmoverERA5

client = arraylake.AsyncClient(token=os.environ["EARTHMOVER_API_KEY"])
source = EarthmoverERA5(
    repo="my-org/era5-subscription",
    client=client,
)
```

## Write Earth2Studio output to Arraylake

Earth2Studio's [`IceChunkBackend`](../../userguide/components/io.md) can write workflow
output to an Arraylake repository. The authenticated `arraylake.Client` obtains the
repository's credentialed `icechunk.Storage`; the backend receives that storage
object:

```python
import os

import arraylake
from earth2studio.io import IceChunkBackend

client = arraylake.Client(token=os.environ["EARTHMOVER_API_KEY"])
storage = client.get_icechunk_storage("my-org/my-output-repo")
io = IceChunkBackend(storage=storage, branch="main")
```

The repository must already exist. Create it with
`client.create_repo("my-org/my-output-repo")` or through the Arraylake web interface.
Earth2Studio workflows then use the backend's normal `add_array`, `write`, and
`commit` operations. For direct Xarray writes outside an Earth2Studio workflow, see
[`icechunk.xarray.to_icechunk`](https://icechunk.io/en/stable/reference/xarray/#icechunk.xarray.to_icechunk).

## Use custom Arraylake repositories

Private or custom repositories are opened with `EarthmoverCustomRepo` (analysis data)
or `EarthmoverCustomRepo_FX` (forecast data with a lead-time dimension). The Marketplace
classes above are presets for one listing each: they pin the group layout and apply
dataset-specific checks, such as the ERA5 hourly time steps. The custom classes take
the group layout explicitly and only check that the requested times exist in the
repository:

```python
from datetime import datetime, timedelta, timezone

from earth2studio.data import EarthmoverCustomRepo, EarthmoverCustomRepo_FX

# One group, several groups, or the repository root (group=None, the default).
source = EarthmoverCustomRepo(
    repo="my-org/my-analysis-repo",
    group=["surface", "levels"],
)
data = source(datetime(2024, 1, 1), ["t2m", "msl", "z500"])
```

A Marketplace subscription is an Arraylake repository like any other, so the custom
classes open it too. This reads the Brightband IFS forecast listing, which keeps its
variables in the repository root, without the `EarthmoverBrightbandIFS_FX` preset:

```python
forecast = EarthmoverCustomRepo_FX(
    repo="my-org/ecmwf-ifs-15-day-forecast-open-subscription",
    group=None,
)
# Yesterday's 00 UTC run.
init_time = datetime.now(timezone.utc).replace(
    hour=0, minute=0, second=0, microsecond=0, tzinfo=None
) - timedelta(days=1)
data = forecast(
    init_time,
    [timedelta(hours=0), timedelta(hours=6)],
    ["t2m", "u10m", "msl"],
)
# data.dims: ("time", "lead_time", "variable", "lat", "lon")
```

The repository must use a regular one-dimensional latitude/longitude grid and
`datetime64` time coordinates; forecast repositories also need a lead-time dimension
such as `lead_time` or `step`. All requested variables must be on one grid.

Variables are resolved across all listed groups, in this order:

1. A repository variable named exactly like the requested id.
2. GRIB parameter identifiers, short names (`GRIB_shortName` or `short_name`), CF
   variable names, and CF standard names.
   A height in the id, such as the 10 m of `u10m`, is matched against a height
   coordinate on the variable.

Earth2Studio raises an actionable `ValueError` if a requested variable cannot be
resolved unambiguously; it never guesses between levels or heights.

`preprocess` adapts repositories that do not fit these rules. It is a function applied
lazily to each opened group, like `preprocess` in `xarray.open_mfdataset`. Use it to
name or derive variables, pick an ensemble member, sort latitude, or convert a
calendar. For example, regridded CMIP6 output with a `noleap` calendar, a `realization`
dimension, and a wind field that carries no usable metadata:

```python
def preprocess(ds):
    ds = ds.sel(realization="r1i1p1f1")
    ds = ds.convert_calendar("standard", use_cftime=False)
    # Choose a variable explicitly by giving it the requested name.
    return ds.assign(u100m=ds["ua"].sel(height=100.0))


cmip = EarthmoverCustomRepo(
    repo="my-org/cmip6-ssp585",
    group="daily",
    preprocess=preprocess,
)
data = cmip(datetime(2050, 7, 1, 12), ["t2m", "u100m", "msl"])
```

Dimensions such as `realization` raise an error by default, because the output would
not follow the data source protocol shape. Select one member as above, or pass
`keep_extra_dims=True` to get `[time, realization, variable, lat, lon]` for use outside
Earth2Studio models and workflows.

## Learn more

- [Earthmover Marketplace](https://app.earthmover.io/marketplace)
- [Marketplace data-user documentation](https://docs.earthmover.io/marketplace/data-users)
- [Arraylake installation](https://docs.earthmover.io/setup/installation)
- [Earth2Studio data sources](../../userguide/components/datasources.md)
- [Earth2Studio IO backends](../../userguide/components/io.md)
