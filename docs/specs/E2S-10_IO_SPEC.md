# E2S-10: Earth2Studio IO Backend Protocol

## Purpose

Write model and data-source DataArrays to storage without converting them to
tensors and coordinate dictionaries, preserving the coordinates and metadata that
make stored fields self-describing. Models, sources and regridders already exchange
`xr.DataArray` (see [E2S-06_MODEL_CONTRACT_SPEC.md](E2S-06_MODEL_CONTRACT_SPEC.md)); this contract
moves IO onto the same payload so drivers write what models yield:

```python
io.add_array(template)
for y in islice(model.create_iterator(x), nsteps):
    io.write(y)
io.close()
```

This revision also adds lifecycle methods, so the protocol changes once for
DataArray writes and finalization together.

## Contract

### Interface

```python
@runtime_checkable
class IOBackend(Protocol):
    def add_array(self, template: xr.DataArray) -> None: ...
    def write(self, x: xr.DataArray) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
```

- `add_array` creates storage for the arrays described by `template`: dimension and
auxiliary coordinates, then one array per variable.
- `write` stores `x` at the positions its coordinate labels identify.
- `flush` blocks until every earlier write is visible to readers of the store. The
backend stays writable. For a transactional store, those readers are the open
transaction's; other readers see the writes once committed.
- `close` flushes, finalizes the store and releases resources. Transactional
backends commit on close (Icechunk), so `close` may raise if finalizing fails. Later
writes raise; repeated `close` calls are no-ops.

Backend-specific methods (`read`, `__getitem__`, commits, `to_xarray`) remain on
the implementations and are not part of the protocol. Any store can be opened with
Xarray (see Round Trip).

A backend whose storage several processes can share may also expose
`write_blocks: dict[str, int]`: the largest chunk or shard extent per dimension
over its stored data arrays, the smallest unit two writers can update
independently. Distributed execution reads it to reject stores that ranks would
share (see [E2S-11_EXECUTION_CONTRACT_SPEC.md](E2S-11_EXECUTION_CONTRACT_SPEC.md)). `ZarrBackend`,
`IceChunkBackend` and `AsyncZarrBackend` provide it.

### Templates

A template is a DataArray whose field values are never read: normally an
allocation-free `coord_array` signature, though any DataArray works. `add_array`
reads only its dimensions, coordinates, dtype, name and attributes.

```python
signature = model.output_coords(model.input_coords())  # (batch, lead_time, ...)
template = output_template(
    signature,
    leading={"ensemble": members, "time": times},  # replaces the dynamic prefix
    coords={"lead_time": leads},                   # run extent of fixed dims
)
io.add_array(template)  # (ensemble, time, lead_time, variable, lat, lon)
```

- **Concrete.** Every dimension is nonempty, none is dynamic, and dimension labels
are unique. Planning
signatures must be concretized first (see `output_template` under Shared Helpers);
`add_array` raises `ValueError` otherwise.
- **Naming.** With a `variable` dimension, each label becomes one stored array over
the remaining dimensions, in template order. Without one, the template's `name` names a
single array; a template with neither raises `ValueError`. Array names share a
namespace with coordinates, so a name matching a coordinate raises `ValueError`.
Labels are used
verbatim, including temporal-statistic qualifiers such as `tp:sum:6h` (see Array
Names).
- **dtype.** Arrays take the template's dtype; `coord_array` defaults to `float32`.
Unwritten positions hold the backend's fill value, NaN for floating dtypes.
- **One extent per dimension.** Arrays in one backend share each dimension's
coordinates. Adding an array whose shared dimension or auxiliary coordinates
differ from the store raises `ValueError`. Re-adding an existing array with the
same dimensions is a no-op, so reopened stores and resumed runs can call
`add_array` unconditionally.
- **Fixed extent.** A store's dimensions do not grow after creation. Appending along
a dimension is out of scope (see Open Questions).

Outputs whose coordinates differ go to separate backends. A multi-slot model's `y` is a tuple of
DataArrays with differing coordinates, so drivers write each slot to its own backend; one backend
may hold several slots only when their shared dimensions agree.

### Writes

`write(x)` locates `x` in the store by coordinate label, never by position.

- `x` has the dimensions of its target arrays in the same order. Missing,
additional or reordered dimensions raise `ValueError`.
- Along each dimension, `x` holds any nonempty subset of the store's labels, in any
order and without duplicates. Dimensions without labels must span the whole stored
axis; they never broadcast. An unknown label raises `ValueError` before anything
is written. Several `lead_time` entries in one write are allowed, so chunked model
steps write directly.
- `x` writes one array per `variable` label, or the array named `x.name` when it has
no `variable` dimension. Writing to an array that `add_array` did not create
raises `ValueError`; writes never create arrays implicitly.
- Auxiliary coordinates and attributes on `x` are not compared with the store or
written again. `add_array` wrote them once.
- Backends may restrict which subsets they accept and must document it, raising
`ValueError` for unsupported writes. `AsyncZarrBackend`, for example, requires
dimensions outside its parallel dimensions to be written in full. It takes only
the names of those dimensions at construction (`parallel_dims`, by default
`ensemble`, `time` and `lead_time`); their labels come from the `add_array`
template like any other dimension's.

#### Payloads and ownership

`x` may be NumPy-, CuPy- or Torch-adapter-backed on any device. Moving data to the
storage device is the backend's job; callers never convert first.

A backend borrows `x` and never modifies its values, coordinates or attributes. A
backend that returns before the data is stored copies whatever it needs first, so
callers may reuse or release `x` immediately. This mirrors the model ownership rules
and protects rollouts from backends that would otherwise convert units or dtypes in
place.

### Array Names

Stored array names are the `variable` labels, verbatim. Statistic qualifiers carry
quantity identity (see [E2S-03_TIME_STATISTICS_SPEC.md](E2S-03_TIME_STATISTICS_SPEC.md)), so the
name is enough to rebuild `earth2studio_statistics` with `coord_array` or
`coord_array_like` on read. No statistics attribute is stored.

Zarr and netCDF accept `:` in names. Some environments do not: local Zarr stores
create one directory per array, and Windows forbids `:` in file names. A backend
may offer an opt-in name mapping for these cases. A mapped store records the original
label in each array's `earth2studio_variable` attribute so readers can restore it.
Mapping is never the default.

### Metadata

`add_array` persists:

- dimension coordinates with their attributes;
- auxiliary coordinates (curvilinear and projected latitude/longitude, point
geometry) as arrays over their own dimensions. Each data array lists them in a
CF `coordinates` attribute so Xarray opens them as coordinates;
- the template's attributes on every data array, including grid metadata
(`earth2studio_grid_id`, `earth2studio_crs` and the definition's attributes) and
user metadata such as `units`.

It drops the signature markers `earth2studio_kind`, `earth2studio_schema_version`
and `earth2studio_dynamic_dims`, and `earth2studio_statistics`, which the labels
determine. A format that cannot store an attribute value natively, such as a
dictionary or list in netCDF, stores it as a JSON string.

### Round Trip

After `flush`, opening the store with Xarray (`xr.open_zarr`, `xr.open_dataset`, or
the in-memory dataset) yields, for each array:

- the written values, with fill values at unwritten positions;
- dimension coordinates equal to the template's: `time` as `datetime64` and
`lead_time` as `timedelta64` in the store's time unit (see below), and other labels
unchanged. Xarray may decode netCDF dates outside the nanosecond range as `cftime`
dates;
- the template's auxiliary coordinates and coordinate attributes;
- the persisted attributes above, so `infer_grid` recovers the template's grid.

### Time Units

`plan_arrays` converts datetime and timedelta coordinates to one unit, read from
`EARTH2STUDIO_TIME_UNIT` (`ns`, `us`, `ms` or `s`; default `ns`) each time it plans
a template. A conversion that would overflow, such as the year 311 in nanoseconds,
or lose precision raises `ValueError`; labels are never wrapped, truncated or given
another unit. Each backend records the unit: netCDF in CF `units`
(`<unit> since 1970-01-01 00:00:00` with a `proleptic_gregorian` calendar, or
`<unit>` and a `dtype` attribute for durations), Zarr in the array data type. A
reopened store keeps its recorded unit whatever the setting says: templates,
writes and reads are matched against stored labels in the stored unit. See the
[coordinates user guide](../userguide/components/coordinates.md#time_unit_userguide).

### Rules

| Rule  | Requirement                                                                            |
| ----- | -------------------------------------------------------------------------------------- |
| `I1`  | `add_array` never reads field values from the template                                 |
| `I2`  | `add_array` rejects dynamic or zero-sized dimensions with `ValueError`                 |
| `I3`  | Each `variable` label, verbatim, names one array; otherwise the template's `name` does |
| `I4`  | Arrays share coordinates; re-adding an identical array is a no-op, from any instance   |
| `I5`  | `write` locates by label; unknown labels, arrays or dims raise `ValueError` first      |
| `I6`  | `write` accepts any label subset, including several `lead_time` entries                |
| `I7`  | `write` never modifies `x`; non-blocking backends copy before returning                |
| `I8`  | `write` accepts NumPy-, CuPy- and Torch-adapter-backed arrays                          |
| `I9`  | After `flush`, the store round-trips values, coordinates and persisted attributes      |
| `I10` | Signature markers and `earth2studio_statistics` are not persisted                      |
| `I11` | `close` flushes and finalizes; later writes raise and repeated closes are no-ops       |
| `I12` | Time labels use the store's time unit; overflow or precision loss raises `ValueError`  |

A shared test suite in `test/io/` checks these rules for every migrated backend.
There is no runtime conformance checker: backends are few and rarely added.

### Shared Helpers

`earth2studio/io/utils.py` holds the logic previously duplicated in each backend:
`plan_arrays` validates a template against the store and lists what to create, and
`plan_write`/`plan_read` validate a field or selection and map its labels to stored
positions (contiguous runs become slices). Backends implement only storage.

It also plans templates for drivers, replacing per-driver and per-recipe output
coordinate assembly:

```python
def output_template(
    signature: xr.DataArray,
    leading: Mapping[str, ArrayLike],
    coords: Mapping[str, ArrayLike] | None = None,
) -> CoordinateSystem: ...
```

- `leading` replaces the signature's dynamic prefix with concrete dimensions, in
the given order. It may hold more or fewer dimensions than the prefix it replaces.
- `coords` replaces labels of fixed dimensions, such as the run's `lead_time`
extent. Spatial replacements raise, as in `coord_array_like`.
- Grid metadata, auxiliary coordinates, dtype, name and user attributes carry over;
the result is allocation-free and has no dynamic dimensions.

### DataFrame Backends

Tabular streams (see
[E2S-11_EXECUTION_CONTRACT_SPEC.md](E2S-11_EXECUTION_CONTRACT_SPEC.md#dataframe-streams))
write through a second protocol with the same lifecycle:

```python
@runtime_checkable
class FrameIOBackend(Protocol):
    def add_table(self, schema: FrameSchema) -> None: ...
    def write(self, x: pd.DataFrame | cudf.DataFrame) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
```

- `add_table` creates storage for frames holding the schema's columns, which
include `time` and, for ensembles, `ensemble`. Adding the same schema again is a
no-op and a different one raises `ValueError` (as `I4`).
- `write` stores the rows of `x`, a pandas or cuDF frame, keyed by its `time`
and `ensemble` columns.
Rows for one key may arrive over several writes. Writing a key again after a
flush replaces it, so a rerun item overwrites its earlier rows.
- `flush` and `close` behave as for `IOBackend` (`I9`, `I11`).

`ParquetBackend(root)` buffers rows until `flush`, then writes one file per key,
`{root}/{time}.parquet` or `{root}/{time}_ens{member}.parquet` with `time` as
`YYYYmmddTHHMMSS`, through a hidden temporary file and an atomic rename. Every
file uses the schema's dtypes, with string and object columns as Arrow strings
and times and durations in nanoseconds, so files agree even where a column is all
null. Each
item writes only its own files, so no collective or append is needed, and
`write_blocks` is 1 along `time` and `ensemble`. Keys without rows, such as an
item whose frames were all empty, write no file. `add_table` also raises if
`root` already holds files with another schema. `pd.read_parquet(root)` reads
the whole stream back.

### Migration

The legacy tensor protocol is replaced, not deprecated alongside. Development will
proceed in two steps:

1. **Protocol and foundation.** This spec, the protocol, shared helpers, the shared
  test suite and `XarrayBackend`. `run.py` plans its template with a DataArray helper
   replacing `_output_dimensions`. Unmigrated backends keep the legacy signature, and
   `run.py` annotates `io` with a private copy of the legacy protocol so drivers and
   CI keep working.
2. **Backends and drivers.** Migrate `ZarrBackend`, `IceChunkBackend`,
  `NetCDF4Backend`, `KVBackend` and `AsyncZarrBackend`. Move `run.deterministic`,
   `run.diagnostic` and `run.ensemble` to `io.write(y)`,
   and examples, recipes and tests with them. Remove the private
   legacy protocol, `_output_dimensions` and `split_coords` from IO paths. Recipes
   with their own scoring IO, such as s2s, migrate separately.

Breaking changes for users:

- `add_array(coords, array_name, data=...)` becomes `add_array(template)`; initialize
values with a `write` instead of `data=`.
- `write(tensor, coords, array_name)` becomes `write(x)`.
- Writes no longer create arrays implicitly.
- Curvilinear stores no longer add synthetic `ilat`/`ilon` dimensions. Arrays use
the grid's own dimensions (`y`, `x`; see [E2S-02_GRID_SPEC.md](E2S-02_GRID_SPEC.md)) with
latitude/longitude as auxiliary coordinates, so readers of existing stores change.

### Open Questions

- Should stores grow along a dimension (`time` for operational cycling, or runs
whose extent is discovered rather than declared)? Zarr supports resizing, but
growing a store from several ranks needs coordinated position assignment.
- Chunking options differ by backend (`chunks`, `chunked_coords`, `shard_coords`).
Should they share one name and meaning?
- Should backends export statistics as CF `cell_methods` and time bounds, alongside
the qualified labels? CF would name `t2m` and `t2m:mean:24h` the same, so they
could not share a store.
