**Point your coding agent here:** “Read `migration.md` on `1.0.0-rc`. Convert coordinates
first, then migrate each affected component to its new protocol. Verify outputs.”

# Earth2Studio 1.0 migration checklist

Compared: `main` → `1.0.0-rc`. Trust RC code over old examples.

## New concepts: coordinates first

Update custom components to the RC protocols linked below. Shared changes:

- **Coordinate object:** `CoordSystem` (ordered dictionary) → `CoordinateSystem`
  (`xr.DataArray` signature, from `earth2studio.utils.type`). Build with `coord_array`;
  derive with `coord_array_like`. Signatures describe shape/dtype/coordinates, hold no field
  values, and allocate no field storage. Do not read their `.values`.
- **Grid object:** use `grid=` whenever possible. Pass a registered grid name or
  `GridDefinition` from `earth2studio.grids`; it supplies spatial axes, geometry, and CRS.
  Keep native projected/curvilinear axes and auxiliary lat/lon. A CRS alone is not a grid.
- **Grid labels:** library output carries an `earth2studio_grid_id` label, which `infer_grid` and model
  handshakes trust without comparing coordinate values. After reversing latitude,
  rolling longitude or converting it to −180..180, drop the label
  (`attrs.pop("earth2studio_grid_id")`) so the actual coordinates are used.
- **Longitude bounds:** `subset_indexers(bounds=...)` measures longitude eastward from
  `min_lon`, modulo 360: `(0, 180)` now includes 180°, and out-of-range bounds such as
  `(-190, -170)` select the full box.
- **Field object:** `(torch.Tensor, coords)` → one `xr.DataArray` containing values and
  metadata. Coordinate signatures and concrete fields are different uses of DataArray.
- **Slots:** one input per positional argument; one output directly, multiple as a tuple.
  Implement fixed named parameters. `output_coords(...)` takes one signature per input slot.
  Pack compatible fields together along `variable`, as in model inputs. Separate arguments
  mainly for different grids; avoid unnecessary slots.

Example: replace a `variable, lat, lon` coordinate dictionary with a grid-backed signature:

```python
from earth2studio.grids import LatLonGrid
from earth2studio.utils.coords import coord_array, coord_array_like
from earth2studio.utils.cupy import from_torch

signature = coord_array(
    dims=("variable", "lat", "lon"),
    coords={"variable": old_coords["variable"]},
    grid=LatLonGrid(old_coords["lat"], old_coords["lon"]),
)
x = from_torch(tensor, signature)  # Tensor shape/order must match signature.
signature = coord_array_like(x)   # Describe an existing field without copying values.
```

- Dictionary key order → `.dims`; lengths → `.sizes[dim]`; labels → `.coords[dim].values`.
  Select/reorder fields with `.sel()` / `.transpose()`. Preserve metadata when wrapping outputs.
- Empty wildcard axes → explicit leading `dynamic=(...)` in `coord_array`. Resolve them
  before execution or storage. Change spatial geometry with a new `coord_array(grid=...)`;
  use `coord_array_like(..., coords=...)` for non-spatial changes.
- Torch internals: `tensor, _ = x.e2s.to_torch()`; return `from_torch(result, output_signature)`.
  Default backend: NumPy on CPU, CuPy on CUDA. `backend="torch"` preserves autograd when
  wrapping tensors. Match model/data devices; use `.e2s.as_numpy()` for explicit CPU export.
- Preserve variable labels, including temporal qualifiers such as `tp:sum:6h`.
  Use datetime arrays for `time`, timedelta arrays for `lead_time`.
- Statistic windows are right-closed: `var:method:w` reduces the stamps in
  `(T − w, T]` and `var:method:start:end` those in `(T + start, T + end]`. Hourly
  accumulations stamped at the end of their hour (`ARCO_ERA5` `tp`, `HRRR_FX` `tp`)
  therefore give `tp:sum:6h` = the 6 hours ending at `T`, the same as `tp06`. Do not
  sum GFS `tp` (a running bucket); use `tp06`.

## Diagnostic models

Target: [DiagnosticModel](earth2studio/models/dx/base.py).

- `y, out_coords = model(tensor, coords)` → `y = model(x)`.
  Multiple inputs: `model(x1, x2)`; multiple outputs: `y1, y2 = model(...)`.
- Convert `input_coords()` / `output_coords(...)` dictionaries to coordinate signatures.
  Preserve concrete leading dimensions; validate fields with `handshake_dataarray` /
  `handshake_time`. Returned metadata must match `output_coords(...)`.
- Add `default_sources()`: one source, a tuple with one source or `None` per input, or `None`.
  Fetch outside the model. Diagnostics have no forcing slots. Keep `.to(device)`.

## Data assimilation models

Targets: [AssimilationModel / StatefulAssimilationModel](earth2studio/models/da/base.py).

- Gridded `CoordSystem` declarations → coordinate signatures. Keep `FrameSchema` for
  tabular slots and pandas/cuDF payloads. Pass signatures separately to `output_coords(...)`.
- Always-tuple outputs → one analysis directly, multiple analyses as a tuple.
  Preserve documented optional observation `None` slots and model-specific request metadata.
- `init_coords()` → initialization slots in `input_coords()`; recurring conditioning →
  `forcing_coords()` on stateful models. Respect each model's observation window.
- `create_generator()` → independent `model(...)` calls, or stateful `initialize`, `step`,
  `create_iterator`. Initialize with inputs then full forcing windows; returns `(analysis, state)`.
  Step takes previous outputs, new dynamic forcing, and `state=state`; omit static forcing.
  Declare `state` positional-or-keyword after slots. Iterators receive forcing via `.send(...)`;
  remove priming `None` / initial-condition yields. Execution hooks, if offered, are iterator-only.
- Add `default_sources()` in input-then-forcing order and `stochastic: bool`.
  Implement model-local `set_rng(seed, reset=True)`; deterministic DA uses a no-op.
  State must be serializable/replayable. Save analysis and state; mutate neither inputs nor state.

## Prognostic models

Target: [PrognosticModel](earth2studio/models/px/base.py).

- Tensor/dictionary calls → DataArray calls and coordinate signatures, as for diagnostics.
  Input history leads are increasing, relative to initialization, and end at or
  before zero (an input ending before zero is a background `initialize` brings up
  to the analysis time).
- Hidden rollout state → `y, state = model.initialize(x)`, then
  `y, state = model.step(y, state=state)`. Multiple outputs: `step(*y, state=state)`.
  `model(...)` returns initialization's forecast and starts fresh each call.
- Implement `forcing_coords()` and `default_sources()` (input-then-forcing order).
  Initialize with inputs then full forcing windows; step with outputs then new dynamic forcing.
  Step forcing lead = final declared forcing lead + current output lead. Static forcing
  slots (no `lead_time`) are initialization-only. Fetch forcing outside the model.
- Iterator first yield is now the first **forecast**, not the initial condition.
  One yield is one core computation, possibly several leads. Supply new forcing with `.send(...)`.
  Hooks use DataArrays/tuples and run only in iterators: rear after initialization/steps,
  front before subsequent steps. Hook results feed the next step.
- State holds continuation history/statics/RNG; save both `y` and state for restart.
  Never mutate inputs or prior state. Declare `state` positional-or-keyword after array slots.
  `PrognosticMixin` supplies private helpers; implement fixed-signature public methods.
- Declare `stochastic`; stochastic models use model-local `set_rng(seed, reset=True)`.
  For `DomainAdaptable` models, assign `model = model.with_region(region)` and re-query signatures.
  `CorrDiffCosmoEra5.set_domain(lat_min, lat_max, lon_min, lon_max, margin_deg, halo)` →
  set `region_margin_deg` / `region_halo`, then `with_region(Region.box(lon_min, lat_min, lon_max, lat_max))`
  (the view adds one bracketing row/column per side).
  `CorrDiffCosmoEra5SDA.load_model(domain=...)` → `region=Region.box(...)`.
  `CBottleSR.set_super_resolution_window(...)` → `with_region(Region.box(...))`;
  `CBottleSR(super_resolution_window=(s, w, n, e))` → `region=Region.box(w, s, e, n)`.
  `InterpCRPSDiT.set_domain(..., halo)` → set `region_halo`, then `with_region(Region.box(...))`.

- `DLESyMLatLon` and `DLESyMv0_ISCCP_ERA5LatLon` are removed: use the native
  `DLESyM` / `DLESyMv0_ISCCP_ERA5`, which run on HEALPix.
  Lat/lon inputs → the models' `default_sources()`, a
  `earth2studio.models.px.dlesym.DLESyMInputSource` over ARCO ERA5 that computes
  `ws10m` and `tau300-700`, fills `sst` over land and regrids onto HEALPix; wrap
  another lat/lon source with `DLESyMInputSource(source, nside=model.nside)`.
  Lat/lon outputs, `to_ll` and `coords_to_ll` → regrid after the model, for example
  `NearestRegridder(model.input_coords().attrs["earth2studio_grid_id"], LatLonGrid(lat, lon))(y)`.
  `to_hpx`, `coords_to_hpx`, `ttr_3h_query_times` and `compute_ttr_3h` have no
  replacement: the source requests `ttr03` from the source it wraps.

## Renamed model and source labels

- `PrecipitationAFNO` (v1) outputs `tp06`, not `tp`.
- `DLESyM` v1.1 outputs `tp06` in meters, not the log-transformed `tp6`.
- `OrbitGlobalPrecip`: inputs `tp24`, `t2m_max`, `t2m_min` → `tp:sum:24h`,
  `t2m:max:-25h:-1h`, `t2m:min:-25h:-1h`; new inputs `sst:max:-25h:-1h` and
  `sst:min:-25h:-1h`. The output is `tp:sum:24h`.
- HRRR projected axes `hrrr_y` / `hrrr_x` → `y` / `x`, with no aliases, on the `HRRR`
  sources and on `StormCast`, `StormCastCONUS`, `StormCastSDA` and `CorrDiffEra5Hrrr`
  (dimensions, coordinates and `self.y` / `self.x` attributes).

## Data sources and fetching

Targets: [source protocols](earth2studio/data/base.py), [fetch_data](earth2studio/data/utils.py).

- Sources already returned DataArrays/DataFrames; keep their source call signatures.
  Follow the `device` convention: NumPy/pandas on CPU, CuPy/cuDF on CUDA.
- `tensor, coords = fetch_data(...)` → `x = fetch_data(...)`; remove `legacy=...`.
  Gridded fetch output order is `time, lead_time, variable, ...`.
- `fetch_data` returns float32 for floating fields, as the tensor path did. Drop
  casts after it; cast yourself when calling a source directly.
- `interp_to` / `interp_method` → `target_grid` / explicit `regridder`.
  Use `infer_grid(model.input_coords())` for a single gridded slot. A target alone handles
  matching/cropping/nearby selection; provide a `Regridder` for the intended interpolation.
- Fetch all declared variables/history. Temporal qualifiers require native source
  support; sampling belongs to the source and `fetch_data` has no `delta_t` override.
  Windows exclude the left endpoint and include the right.
- Declare supported statistics in lexicon `TIME_STATISTICS`; handle them per source.
- `fetch_data` selects the returned `time` and `lead_time` by label; `main` relabelled
  them by position. A custom source must return the requested labels, otherwise
  `fetch_data` raises a `ValueError` naming the source. `CMIP6` nearest-time output keeps
  the requested times in `time` and the sampled times in `time_selected`, which replaces
  `time_requested`.
- Time statistics `sum`, `mean`, `min` and `max` return NaN when any sample in the
  window is missing; `main` skipped them (an all-NaN `sum` gave 0).

## IO objects

Target: [IOBackend](earth2studio/io/base.py).

- `add_array(coords, names)` → `add_array(template)`; `write(tensor, coords, names)` → `write(x)`.
  Names now come from `variable` labels, or `x.name` when there is no variable dimension.
- Build the full output extent with `earth2studio.io.utils.output_template(...)` from an
  output signature. Resolve all dynamic axes; include every time/member/lead to be written.
  Creation reads metadata only, never field values; stores do not grow automatically.
- Writes select positions by coordinate label. Keep dimension order and native spatial axes;
  preserve auxiliary coordinates/CRS in the template. Pass device-backed fields directly.
- `AsyncZarrBackend(parallel_coords={...})` → `AsyncZarrBackend(parallel_dims=(...))`:
  name the dimensions only; their labels come from the `add_array` template.
- Custom backends must add `flush()` and `close()`. Flush before readback; close to finalize
  and release resources, including committing transactional stores.

## Perturbations

Target: [Perturbation](earth2studio/perturbation/base.py).

- `tensor, coords = perturbation(tensor, coords)` → `x = perturbation(x)` for every method.
  Custom perturbations return a DataArray with unchanged shape, dimensions, coordinates,
  and attributes. Never modify the input in place; use the Torch bridge for tensor math.
- `BredVector` / `HemisphericCentredBredVector`: migrate supplied model and seed-perturbation
  callbacks to `DataArray → DataArray`. Tensor/coordinate callbacks no longer work.
- Keep method-specific geometry: Brown/spherical methods require trailing `lat, lon`;
  spherical grids require N:2N or N+1:2N. `LaggedEnsemble` requires leading
  `ensemble, time, lead_time`, with one member per lag. Source-backed methods fetch on input device.
- Preserve noise amplitudes, seeds, and checkpoint behavior. Perturbation RNG is distinct from
  the model `set_rng` contract; Gaussian retains its own checkpointable Torch generator.

## Statistics and metrics

Targets: [Statistic / Metric](earth2studio/statistics/base.py).

- `stat(tensor, coords)` → `stat(x)`; `metric(tensor, coords, truth, truth_coords)` →
  `metric(x, truth)`. Each returns one DataArray, not a tensor/coordinate tuple.
- Convert `output_coords(...)` to coordinate signatures; keep `reduction_dimensions`.
  Reduced dimensions disappear. Align prediction/observation coordinate values explicitly.
- Metrics no longer broadcast `y` against `x`. `y` must have every dimension of `x`
  except `ensemble_dimension` (present only in `x`), with matching coordinate values;
  it is transposed to `x` order. Expand or select `y` before calling.

## Workflows after component migration

Keep `run.deterministic` / `diagnostic` / `ensemble` for single-input/output models without
external forcing. They retain `nsteps`, dictionary `output_coords`, and initial output;
custom iterator loops must publish initial fields separately. Update custom callbacks and
IO using the sections above. For new orchestration, see the [execution contract](docs/specs/E2S-11_EXECUTION_CONTRACT_SPEC.md).

- Runners publish the initial condition at lead 0 when a model's outputs include all of
  its inputs. Output-only variables (diagnostics such as `tp06`) are NaN at lead 0, where
  `main` let the model supply them. Exclude lead 0 from reductions over those variables.
  `Pipeline` writes and scores the selected `output_variables` each step holds and skips
  a step holding none, and diagnostic streams that read them start at the first forecast.
- Runners raise `ValueError` when a source does not cover the model grid on a numeric
  axis (for example a regional source on a global model, or −180..180 longitudes on a
  0..360 model); `main` copied edge values. Resolution is not checked, so a coarser
  source still repeats neighbouring values. Wrap such sources in `RegriddedSource` or
  fetch with `fetch_data(target_grid=...)`.
- Record the model and checkpoint in `ProgressStore(tags=...)` so a resumed run cannot
  mix outputs from different models; a resume that skips items without tags now warns.
- `CoupledRunner` raises `ValueError` for a final lead time at which no stateful
  component's output is due; it used to end the run early without an error.
- `CoupledRunner` does not run component `front_hook` / `rear_hook` (it warns when one
  is set); use its `perturbation=` argument or a connector instead. Reduction windows
  much longer than a consumer's step (about 30 h for a 6 h consumer) can exceed the
  history the runner keeps and fail partway through the run.

## Serving

The beta `earth2studio.serve` package, the `serve` install extra (`earth2studio[serve]`),
the top-level `serve/` directory, and the `make container-service` target are removed.
Use [PhysicsNeMo Serve](https://github.com/NVIDIA/physicsnemo-serve) for deployment.

## Verify

- Build a checklist from each migrated component's rules in [docs/specs](docs/specs/README.md);
  verify every applicable rule. For models, include the [model contract](docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md)
  and, for DA, the [DA contract](docs/specs/E2S-07_DA_MODEL_CONTRACT_SPEC.md),
  alongside conformance tests below.
- Compare two advances: values, variables, dimensions, grids, units, lead times.
  Check forcing, hooks, IO readback, restart, and exactly one initial output where expected.
- Run model tests; PX/DX: `check_prognostic_contract` / `check_diagnostic_contract`
  from `earth2studio.models.conformance`. DA: [test patterns](test/models/da/).
