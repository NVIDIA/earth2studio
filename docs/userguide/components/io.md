# Output Handling { #output_handling_userguide }

IO backends store the labelled DataArrays produced by workflows. `AsyncZarrBackend`
is a good general-purpose default, supporting asynchronous and sharded writes.
Use `ZarrBackend` for synchronous Zarr output, `NetCDF4Backend` for netCDF files,
`XarrayBackend` for in-memory results, or `IceChunkBackend` for versioned output.
See the [IO API](../../modules/io.md) for backend options.

For Icechunk transactions, asynchronous writes, sharding, and cloud storage, see
[Advanced Output Handling](../advanced/io.md).

## Interface

| Method | Purpose |
| --- | --- |
| `add_array(template)` | Create arrays from dimensions, coordinates, dtype, and metadata. |
| `write(x)` | Store values at positions identified by the field's coordinate labels. |
| `flush()` | Wait for pending writes to become visible to readers. |
| `close()` | Flush, finalize the store, and release resources. |

The [`earth2studio.io.base.IOBackend`][interface] protocol requires these four methods;
inheritance is optional. Reading and dictionary-like access are backend-specific
capabilities rather than requirements of the write interface.

See [E2S-10: IO][io-spec] for template, label-based writing, metadata, and lifecycle
requirements.

Every backend stores time and lead time coordinates in the unit
`EARTH2STUDIO_TIME_UNIT` selects (`ns` by default, or `us`, `ms`, `s` for dates
outside 1678 to 2262) and records it in the store. See
[Time Units in Stored Outputs](coordinates.md#time_unit_userguide) for the range
and precision of each unit and the errors raised for labels that do not fit.

[io-spec]: ../../specs/E2S-10_IO_SPEC.md
[interface]: https://github.com/NVIDIA/earth2studio/blob/1.0.0-rc/earth2studio/io/base.py

## Usage

### Declare and Write a Forecast

Given a loaded single-input, unforced model and prepared initial field `x`, plan a
store for the full output horizon. Here `times` contains the initialization times
in `x`, and `lead_times` contains all forecast leads you will write:

```python
from itertools import islice

from earth2studio.io import AsyncZarrBackend
from earth2studio.io.utils import output_template

io = AsyncZarrBackend(
    "forecast.zarr",
    parallel_dims=("time", "lead_time"),
)
signature = model.output_coords(model.input_coords())
template = output_template(
    signature,
    leading={"time": times},  # Resolve the dynamic leading batch prefix
    coords={"lead_time": lead_times},
)
io.add_array(template)

iterator = model.create_iterator(x)
try:
    for y in islice(iterator, nsteps):
        io.write(y)
finally:
    iterator.close()
    io.close()
```

The iterator writes forecasts only. If you also store the initial condition, include
its lead time in the template and write the appropriately selected field separately.
For chunk-producing models, each write may contain multiple forecast leads.

`parallel_dims` names the axes that can be written independently; their labels
come from the template like those of any other axis. Here, writes can select
initialization times and forecast leads; each write covers the full extent of other
dimensions. The default, `("ensemble", "time", "lead_time")`, also lets writes
select ensemble members.

Close the backend when the workflow finishes; `earth2studio.run` does not close it
for you. With Icechunk, `flush` exposes pending writes within the open transaction,
while `close` commits the output.

### Read Results

Backends with `read`, such as `XarrayBackend`, accept a template or a mapping from
every dimension to the requested labels:

```python
from earth2studio.io import XarrayBackend

memory = XarrayBackend()
memory.add_array(y)
memory.write(y)
field = memory.read(y)
memory.close()
```

Pass `device="cuda:0"` for a CuPy-backed result where supported. Stored formats can
also be opened directly with Xarray, for example:

```python
import xarray as xr

dataset = xr.open_zarr("forecast.zarr")
```

## Tabular Output

Streams that yield DataFrames, such as cyclone tracks, are written by a
`FrameIOBackend` instead. `ParquetBackend` writes one Parquet file per forecast time
and ensemble member:

```python
import pandas as pd
from earth2studio.io import ParquetBackend, ZarrBackend

output = {
    "forecast": ZarrBackend("forecast.zarr"),
    "tracks": ParquetBackend("tracks"),
}
Pipeline(runner, output=output).run(items)
tracks = pd.read_parquet("tracks")
```

## Create Your Own Backend

Implement the four methods in a local class. Validate templates and writes before
modifying storage, preserve coordinate and grid metadata, and make `flush` and
`close` reflect your storage system's visibility and durability guarantees. Reading
is optional; clearly document any restrictions on partial writes or concurrency.
