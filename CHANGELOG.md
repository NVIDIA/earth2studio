<!-- markdownlint-disable MD024 -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0a0] - xxxx-xx-xx

### Added

- Added `ACE2SXSHiELDData` for the published ACE2S-X-SHiELD initial conditions and
  forcing, and `earth2studio.data.ACE2p5ERA5` for the Ai2 reference Zarr stores.
- Added a 4° Gaussian grid (`gaussian-4deg`) and ACE2.5 diagnostic lexicon entries.
- Added the ACE2.5-ERA5 daily, 6-hourly, and 4° prognostic models, the
  ACE2S-X-SHiELD prognostic model, and the HiROv2 downscaler.

- Eval recipe: `load_args_by_member` builds one ensemble from multiple
  prognostic checkpoints for online scoring.
- `DWDSynop` reads live SYNOP surface observations from DWD’s German and
  international BUFR feeds.
- `DWDSynop` defaults to wide NNJA-style observation frames for `HealDAv2` and
  supports `layout="long"`.
- `Pipeline` lead-time reductions per stream, such as weekly means with `LeadWindow`.
- `EarthmoverCustomRepo` analysis data source for custom or private Earthmover
  Arraylake repositories, with an explicit `group` layout and a `preprocess` hook.
- `EarthmoverCustomRepo_FX` forecast data source for custom or private Earthmover
  Arraylake repositories, with an explicit `group` layout and a `preprocess` hook.
- `EarthmoverCustomLexicon`, the union of the Earthmover Marketplace lexicons, used by
  the custom repository data sources.
- Earthmover data sources also match variables by a `short_name` attribute, as stored
  by dynamical.org repositories, when it agrees with the variable's `GRIB_paramId` and
  `standard_name`.
- Earthmover data sources convert pressure stored in hPa or mbar and more spellings of
  degrees Celsius.
- `earth2studio.run.stored_coords` returns the coordinates a `Pipeline` will store
  for each stream, so a scorer or verification store can be set up before the
  pipeline runs.
- DataFrame output streams: runners may declare a `FrameSchema` stream and yield
  `pd.DataFrame` outputs, which `Pipeline` scores and writes through the new
  `FrameIOBackend` protocol. `ParquetBackend` stores one Parquet file per time and
  member.
- `CDS_ERA5` serves ERA5 on the 137 model levels from the
  `reanalysis-era5-complete` dataset: `u`, `v`, `w`, `t`, `q`, `clwc`, `ciwc`,
  `crwc` and `cswc` with the suffix `k` (e.g. `t137k`), as in `ARCO_ERA5`.
- `Pipeline.run_items`, which runs a rank's work items and can be overridden to run
  items that become known during the run.
- `DerivedHDW` diagnostic for the Hot-Dry-Windy Index, a fire weather index from
  near-surface wind speed and vapor pressure deficit.
- TC tracking recipe: unstable batches are retried by whichever rank is free, as soon
  as the unstable attempt is written, instead of on the same rank.
- TC tracking recipe: WeatherNext 2 Cyclones with its built-in cyclone tracker,
  and a notebook comparing its intensities with those of TempestExtremes.
- TC tracking recipe: analysis notebooks and their helpers in `analysis/`, with a
  lightweight environment of their own; all units metric.
- `WeatherNext2` prognostic model: Google DeepMind's operational WeatherNext 2, with its
  four checkpoints.
- `NomadsGDASObsConv(dump="gfs")` reads the early-cutoff GFS observation dump, posted
  about 3 h after the cycle time instead of about 6 h for the GDAS dump.
- Scorecard updates: a WeatherNext 2 scorecard, IFS analysis initial conditions, and a
  restructured docs page.

### Changed

- Renamed the AIDA assimilation models to `WeatherMesh5CDA` (analysis only) and
  `WeatherMesh5CWithDA` (analysis plus forecast), and the `da-aida` extra to
  `da-weathermesh5c`, to avoid a naming conflict with another product.
- Eval recipe online scoring writes statistics on a thread pool for faster writes.
- Eval recipe window means over lead time move from the `window_mean` runner to
  `output.lead_window`, applied through `Pipeline` with `LeadWindow` for any runner.
  Stored variables carry the window in their labels (`t2m:mean:720h`), so sources
  with native time statistics verify them.
- HealDA v2 model refresh: `HealDAv2` now loads the new Muon-trained checkpoint by
  default, with improved forecast skill. Hugging Face pinned to a commit; healda moved
  to 0.2.0.
- Eval recipe online fair CRPS uses a faster sort-based kernel from 8 members up.
- Earthmover data sources no longer copy the attributes of the first requested
  variable, such as its `units`, to the returned array.
- Renamed the Earthmover data sources and lexicons to the provider's spelling:
  `EarthmoverERA5`, `EarthmoverBrightbandIFS`, `EarthmoverBrightbandIFS_FX`,
  `EarthmoverERA5Lexicon`, `EarthmoverIFSLexicon` and
  `EarthmoverIFSInitialConditionLexicon`.

### Deprecated

- `AsyncZarrBackend(parallel_coords=...)`: name the dimensions with `parallel_dims`
  (default `("ensemble", "time", "lead_time")`). Their labels now come from the
  `add_array` template; `parallel_coords` still works by its keys and warns.
- The `EarthMover*` names (`EarthMoverERA5`, `EarthMoverBrightBandIFS`,
  `EarthMoverBrightBandIFS_FX` and the `EarthMover*Lexicon` classes) still import, with
  a `DeprecationWarning`; use the `Earthmover*` names.

### Removed

### Fixed

- `reduce_statistics` hides its progress bar when there are no reductions to
  run.
- TC tracking recipe: the `DetectNodes` commands of all configs search the warm core
  within 1 degree of the pressure minimum and take the wind within 2 degrees, as in
  the tropical cyclone example of TempestExtremes (Ullrich et al. 2021); they had 0
  and 5 degrees. Tracks made with the old values are not comparable with new ones.
- `CFS_FX_Flux`, `CFS_Reforecast_FX_Flux` and `IFS_ENS_FX` return NaN instead of
  9999 for masked GRIB points.
- `ISD` returns the largest cloud fraction across all reported layers and total
  cover for `tcc`.
- `CorrelatedSphericalGaussian` draws spatially correlated noise independently
  for each batched ensemble member.
- `ISD` preserves leading zeros in station IDs when reading observations.
- `IBTrACS` matches exact observation times and excludes rows between requested
  tolerance windows.
- `energy_score` preserves float32 precision above 25 members when the mean is
  large relative to spread.
- `split_coords` returns an empty tensor list when the selected axis has no
  labels.
- `normalize_time_tolerance` raises `ValueError` for negative symmetric
  tolerances or `NaT` bounds.
- `crps` (non-fair) returns NaN for NaN observations and NaN ensemble members, like
  `crps(fair=True)`, instead of a finite score (0.0 for a NaN observation).
- `OISST(device="cuda")` returns a CuPy-backed array on the requested device instead
  of raising `ValueError: NumPy backend requires a CPU device`.
- `OPERA` returns `tprate` in kg m-2 s-1 (converted from the mm h-1 stored in the
  files) and supports `tpf` as the same quantity, so `tprate` has one unit across
  data sources. The vocabulary entry for `tprate` now documents kg m-2 s-1.
- Fixed noisy StormScope Flash GOES forecasts when a missing input band masked
  every history patch; fill raw NaNs before normalization and patch masking.
- `CAMulator` converts the CO2 forcing from ppm to mol mol-1 in float64; the
  float32 round trip lost one ulp for some values and broke bitwise agreement
  with the CREDIT toolbox after a few steps.
- `CFS_FX_Flux` and `CFS_Reforecast_FX_Flux` return `tcc`, `hcc`, `mcc` and `lcc` as
  a 0-1 fraction instead of the percent stored in the GRIB files.
- Fixed `ISD` returning multi-hour (3, 6, 12, 24 hour) precipitation totals as
  hourly `tp`.
- Fixed `ISD` returning duplicate observations when the tolerance windows of
  several requested times overlap, and missing observations from the neighboring
  year when a window crosses a year boundary.
- Fixed weighted running variance and standard deviation (`batch_update=True`) to use
  the same weighted denominator as the non-batched statistic.
- Earthmover forecast data sources raise a `ValueError` for lead times that are not
  in the repository instead of a `KeyError`.
- CMIP6 `tcc` and `sic` are now returned as fractions (0-1) instead of percent, detecting
  percent from the field maximum so sparse fields convert correctly.
- Fixed asymmetric cyclic coordinate reorderings in map_coords bypassing the torch.roll
  path.
- `GHCNDaily` returns `sde` from snow depth (`SNWD`) and `sd` from the water
  equivalent of snow on the ground (`WESD`). `sde` returned the day's snowfall
  (`SNOW`) and `sd` the snow depth, which is not a water equivalent.

### Security

### Dependencies

- The `data` extra now requires `earth2bufr` version 0.1.2 or later.
- Raised the `huggingface-hub` and `fsspec` minimums to `1.6.0` and `2024.12.0`
  for reading Zarr stores from Hugging Face buckets.
- Updated the `ace2` extra to fme `v2026.10.0` for the new checkpoints and
  PhysicsNeMo 2.2.2 or later for HiROv2 sampling. The fme update changes
  `conserve_dry_air`, so ACE2-ERA5 results may differ from the prior release.

## [1.0.0] - 2026-11-18

Breaking API changes; see [MIGRATION.md](MIGRATION.md) for upgrade instructions.

### Added

- Grid definitions, registry, regions, and nearest/bilinear regridders.
- `Pipeline` orchestration with runners, output streams, distributed work, and resume.
- `CoupledRunner` and connectors for multi-model coupling.
- WeatherMesh-5c forecasting, AIDA assimilation, and `StormCastConusSDA`.
- Standalone DLESyM atmosphere/ocean components and `DLESyMInputSource`.
- `StormScopeGOESConditioned` and `DerivedPressureLevels` models.
- Lazy STAC access, OISST, composite sources, and `RegriddedSource`.
- Ensemble-aware source protocols, member selection, and member batching.
- Native temporal statistics for ARCO ERA5, WB2 ERA5, GFS, and HRRR.
- NNJA raw conventional dumps, GPS-RO profile metadata, and IASI radiances.
- NumPy/CuPy field backends, an autograd-preserving Torch backend, and `.e2s` accessors.
- Model contract checks and component specifications.

### Changed

- Replaced tensor/coordinate pairs with DataArrays across models, fetching, IO,
  perturbations, and statistics; signatures use `CoordinateSystem` instead of `CoordSystem`.
- Models support multiple input/output slots, explicit forcing, and default data sources.
- Prognostic/stateful assimilation models use explicit `initialize`/`step` state and
  model-local RNG; iterators yield forecasts first.
- Regional models use `DomainAdaptable.with_region`; CorrDiff ERA5-HRRR supports subdomains.
- IO uses metadata templates, label-based writes, and explicit `flush`/`close`.
- `fetch_data` uses `target_grid`/`regridder`; returned time labels must match requests.
- Metrics require aligned truth coordinates without implicit broadcasting.
- Temporal windows are right-closed and propagate missing samples as NaN.
- HRRR spatial axes are now `y`/`x`; ORBIT-2 uses temporal-statistic labels and ARCO ERA5.
- `PrecipitationAFNO` v1 and DLESyM v1.1 output `tp06`; DLESyM precipitation is in meters.
- Torch/CuPy share RMM memory on Linux CUDA; opt out with `EARTH2STUDIO_DISABLE_RMM=1`.
- Migrated examples, eval, HENS, S2S, and scorecards to the new APIs; added HealDA scorecards.

### Removed

- `DLESyMLatLon` and `DLESyMv0_ISCCP_ERA5LatLon`; use `DLESyMInputSource` and regridders.
- Beta serving package, extra, and deployment scripts; use
  [PhysicsNeMo Serve](https://github.com/NVIDIA/physicsnemo-serve).

### Fixed

- HRRR snow depth and GEFS 0.25° precipitation now use meters.
- ISD wind components remain NaN when wind direction is missing.
- Corrected longitude-bound selection and rejected source grids with insufficient coverage.

### Security

- Updated vulnerable dependencies and regenerated dependency locks.

### Dependencies

- Added core CuPy (Linux/Windows), RMM (Linux), and pyproj dependencies.
- Added `weathermesh5c` and `da-aida` extras; updated HealDA.

## [0.20.0] - 2026-10-29

### Added

- Added subseasonal-to-seasonal evaluation capability in the eval recipe. Added
  **`WindowMeanForecastPipeline`** in `src/pipelines/seasonal.py` and
  **`WindowMeanSource`** in `src/data.py`.
- Added the distilled ERA5 -> HRRR model (`CorrDiffEra5HrrrDistilled`), now the
  default of `CorrDiffEra5Hrrr.load_model`; pass `distilled_model=False` for the
  50-step teacher.
- Added StormScope Flash variants of `StormScopeGOES` and `StormScopeMRMS` for accelerated
  StormScope inference over CONUS domain, including crop-based inference.
- Added HealDA v2 (`HealDAv2`), a global machine-learning data-assimilation model that
  maps a 48-hour sequence of satellite and conventional observations to a 104-channel,
  0.25° atmospheric analysis on a regular latitude-longitude grid (`da-healda-v2` extra).
  It is called as `model(prepbufr, gpsro, satwnd, *sensors)` with one wide NNJA frame
  (`layout="wide"`) per stream in `input_coords()` order, and raises on long frames.
- Added an `original_event` option and report time/latitude/longitude columns to
  `NNJAObsConv`; report-time filtering preserves complete PrepBUFR profiles.
- Added a `detector` column to `NNJAObsSat` carrying the CrIS field-of-view index.
- Added `scan_quality`, `granule_quality` and `footprint_quality` columns to
  `NNJAObsSat` carrying the ATMS, CrIS and IASI footprint-level provider flags.
- Added a `cycle_time` column to the NCEP observation sources (`NNJAObsConv`,
  `NNJAObsSatwnd`, `NNJAObsSat`, `NomadsGDASObsConv`): the cycle of the file each row
  was decoded from, since an observation at a file's window edge can be in two files.
- Added Google Cloud mirror via `source="google"` to ECMWF open-data sources.
- Added a `layout` option to `NNJAObsConv`, `NNJAObsSatwnd`, `NNJAObsSat` and
  `NomadsGDASObsConv`: `"wide"` returns one row per report level, wind or footprint
  with one `observation_<variable>` column per variable (per-channel values as lists
  for satellites); `"long"` (default) is unchanged.
- Added `fetch_dataframes`, which fetches several DataFrame requests concurrently, each
  a data source with a schema such as a model's `input_coords()` entry, given as a list
  (returns a list) or a dict (returns a dict).
- Added `InterpCRPSDiT`, a CRPS DiT temporal interpolation model with sub-hourly output.
- Eval recipe: `scoring.online.verification_sources` scores one online rollout
  against several named truth sources in a single pass, writing
  `stats__<name>.zarr` and `scores__<name>.zarr` per reference.

### Changed

- `NNJAObsSat` returns a row for every decoded channel: a missing or unconvertible value
  is a NaN observation instead of a dropped row, so every footprint appears.
- ECMWF open-data sources accept a `client_kwargs` dictionary for
  `opendata.Client`.
- The NCEP observation sources (`NNJAObsConv`, `NNJAObsSatwnd`, `NNJAObsSat`,
  `NomadsGDASObsConv`) decode BUFR with earth2bufr instead of PyBufrKit. Rows and
  values are unchanged except PrepBUFR station identifiers with non-ASCII bytes,
  which now carry spaces instead of U+FFFD.
- The NCEP observation frames use `pd.ArrowDtype` columns throughout: missing values
  are nulls (including missing satellite observations), string columns are
  dictionary-encoded, and the `NNJAObsSatwnd` quality indicators are
  `list<struct<application, confidence>>` instead of Python lists.
- `NNJAObsSatwnd` reads each field from its first occurrence in the message template.
- `NNJAObsSat` decodes only the `sensor_indices` channels of an IR sounder and returns
  IASI and CrIS brightness temperature from a single Planck conversion.
- `decode_workers` of the NCEP sources sets the threads transforming decoded batches;
  the decode runs on earth2bufr's thread pool.
- The NNJA and GDAS conventional lexicon modifiers are the identity; the decoders
  return Earth2Studio units.
- `fetch_dataframe` keeps the attributes the data source sets on the returned frame
  and adds `request_time` and `request_lead_time` to them, instead of replacing them.
- `obstore_read_chunked` and `obstore_fetch_to_cache` take `chunk_size`,
  `max_concurrent` and `hedge_after` (re-request a range still outstanding after a
  delay); defaults are unchanged. The NNJA sources download cycle files in larger
  ranges with more in flight and re-request stalled ranges.
- Updated CBottle Tropical Cyclone and Infill checkpoints to new EMA version
- Added checkpointing support for AtlasCRPS model

### Fixed

- `NNJAObsConv` and `NomadsGDASObsConv` decode PrepBUFR files from before 2007, which
  number their message types 230-249 instead of 102-121, and raise on a PrepBUFR file
  with no known message family instead of returning no rows.
- PrepBUFR messages dated 2000 (edition 3, year of century 100) get the year 2000
  instead of 100, so their observations are no longer dropped by the time window.
- `NNJAObsConv`, `NNJAObsSatwnd` and `NNJAObsSat` raise when a file, any of its
  messages, or any DX-table message fails to decode, instead of silently returning
  fewer rows.
- `NNJAObsSat` skips sensors outside their archive years in a multi-sensor request
  instead of failing the whole request.
- NNJA, GDAS and UFS observation sources read the cycle files whose ±3h span a request
  overlaps, and keep only rows inside each requested window; requests no longer miss
  cycles (#967).
- `CorrDiffCosmoEra5`: updated the Hugging Face checkpoint revision to pick up the
  corrected `rea2/stats.json` (ERA5 training-domain statistics instead of global
  statistics).
- Honor custom ensemble dimension names in Brier score coordinate validation.
- Correct the Energy Score ensemble reduction axis when multivariate
  dimensions precede the ensemble dimension.
- Fixed running variance and standard deviation when reducing non-leading or
  multiple dimensions.
- `Aurora1p5` and `Aurora1p5Ensemble`: `tp1h` and `sf1h` are no longer log-untransformed
  a second time, which made hourly precipitation and snowfall about 1000 times too
  small.
- Fixed `ZarrBackend` and `IceChunkBackend` reopening stores containing
  root-level subgroups.
- `datasource_to_file` offsets the requested times by each lead time on its own instead
  of compounding the leads, which fetched times far past the largest lead.
- `DataArrayPathList` keeps size one dimensions when it loads the files, so files with a
  single variable or a single time no longer fail with a dimension mismatch.

### Dependencies

- The `data` extra depends on earth2bufr (the BUFR decoder of the NCEP sources)
  instead of pybufrkit.
- pyarrow>=24 (Table.filter corruption on large single chunks in 18-23)

## [0.19.0] - 2026-09-30

### Added

- Added event scoring to the evaluation recipe and the scorecards.
- Added the ERA5 -> HRRR CONUS generative downscaling model (`CorrDiffEra5Hrrr`).
- Added the NSF NCAR CAMulator CAM6 climate emulator prognostic model
  (`CAMulator`), with its prescribed SST/sea-ice/insolation/CO2 forcing data
  source (`CAMulatorForcing`) and the CREDIT conservation fixers and wind
  artifact filter applied at inference.
- Added Aurora 1.5 Ensemble, SFNO, Pangu, FengWu, FuXi, DLWP, and FCN to the
  docs scorecard
- Added the FuXi-S2S global daily prognostic model (`FuXiS2S`).
- Added WeatherNext 2 Cyclones operational and Mini prognostic model wrappers
  (`WeatherNext2Cyclones`, `WeatherNext2CyclonesMini`).
- Added HRRR land-sea mask and surface geopotential variables.
- Added EUMETSAT MTG-I Lightning Imager (LI) Level-2 pointed lightning data
  source (`MeteosatLI`), providing per-flash, per-group and per-event
  detections from the LFL, LGR and LEF collections as a data frame
- Added group- and flash-level variables to the `GOESGLM` data source
- Added footprint size variables to the optical lightning imager vocabulary:
  `lightning_group_area` and `lightning_flash_area` for `GOESGLM` (native GLM
  footprint area in square meters) and `lightning_group_footprint_pixels` for
  `MeteosatLI`, complementing the existing
  `lightning_flash_footprint_pixels`. These give group and flash detections a
  footprint size for extent-density gridding.
- Added `eager_sessions` option to Pangu6 and Pangu3 to build the extra
  ONNX sessions at construction instead of on first use in a rollout
- Added regional splits to evaluation recipe scoring, in both the online
  and store-then-score pathways: `scoring.regions` takes named coordinate
  boxes and adds a labeled `region` axis to the score stores.
- New eval recipe optional per-member online metrics include MAE
  (`scoring.online.mae`) and log spectral distance (`scoring.online.lsd`)
- Scorecards gain regional, seasonal, monthly, per-init-hour and per-IC
  views with baseline overlays; GraphCast and Atlas CRPS added
- Added `NNJAObsSatwnd`, a data source for the raw NCEP atmospheric motion
  vector dumps in the NNJA archive (1979-present), exposing satellite, subset,
  computation method, height assignment, zenith angle and quality indicators
- `NNJAObsConv` gains `exclude_message_types` to skip PrepBUFR message families
  at decode, e.g. `("SATWND",)` when AMVs come from `NNJAObsSatwnd`
- Added `gps_refractivity` to `NNJAObsConv` and `NomadsGDASObsConv` exposing
  the GPS-RO refractivity levels (`ARFR`, N-units) with `elev` set to the level
  height (`HEIT`), plus `radius_curvature` (`ELRC`) and `geoid_undulation`
  (`GEODU`) columns on GPS-RO rows

### Changed

- Renamed the ERA5 data sources `ARCO` and `CDS` to `ARCO_ERA5` and
  `CDS_ERA5`, respectively. The former names remain as deprecated aliases that
  emit a warning and will be removed in a future release.
- Unified the lightning variable vocabulary across optical lightning imagers
  (GOES GLM, MTG LI) onto `lightning_{event,group,flash}_{count,energy,
  radiance}` names, plus `lightning_flash_duration` and
  `lightning_flash_footprint_pixels`. `GOESGLM` variable ids `flashe` and
  `flashc` are renamed to `lightning_event_energy` and `lightning_event_count`
  respectively.
- Pangu6 and Pangu3 build their extra ONNX sessions lazily and cache them
  on the model, instead of reconstructing them on every rollout call
- `GOES.fetch_array` now logs a warning when a fetched variable has
  fill-valued (NaN) pixels on the Earth disk, indicating a real data quality
  issue at that timestamp; NaNs within 3px of the disk edge, where our
  geometry and NOAA's retrieval can disagree about visibility, are logged at
  debug level instead
- `StormScope` now raises if its normalized state or conditioning contains
  non-finite values not sanitized by `valid_mask`/`conditioning_valid_mask`,
  instead of silently passing them to the diffusion sampler
- Scorecard campaigns score online over 48 initial conditions and the
  score data moved to the HF Earth2Studio assets dataset

### Fixed

- Fixed Aurora 1.5 ensemble rollout noise-cache sizing and cleanup.
- `ZarrBackend` / `IceChunkBackend` can reopen a store containing a scalar
  array (e.g. a CF `grid_mapping` variable) whose `dimension_names` is `None`
- `NNJAObsSat` warns and skips a missing aggregate cycle file instead of failing
  the whole request, matching `NNJAObsConv` and the UFS sources
- `NNJAObsConv` / `NNJAObsSat` download cycle files as concurrent byte ranges
  (`chunked=True`) written atomically, so large aggregates no longer exceed the
  object store's per-request timeout and an interrupted download cannot leave a
  truncated cache file
- `NNJAObsConv` / `NomadsGDASObsConv` GPS-RO decode keeps bending-angle levels
  without their own tangent point, placing them at the occultation's reference
  point instead of dropping them
- Eval recipe: per-member seeding now works for models whose `set_rng` has no
  `reset` argument (for example `Aurora1p5Ensemble`)
- `CorrDiffCosmoEra5SDA`: retuned the default DPS guidance (`sda_std_obs`
  `0.5` -> `0.75`, `sda_gamma` `5e-5` -> `7.5e-5`) to keep the observation-guided
  analysis stable (the old defaults could diverge to non-finite output).
- Fixed empty reduction dimensions in statistics, skipping for mean and
  rejecting as undefined for variance/std reductions.
- `StormCast.__call__` no longer writes its output into the input tensor.
  The initial condition passed in is left untouched, matching `StormCastCONUS`
- Evaluation recipe: clearing resume markers no longer races between
  ranks. Concurrent removal of the same progress directory retries until
  the directory no longer exists

## [0.18.0] - 2026-08-31

### Added

- Added model scorecards to the documentation (beta): one page per model with
  interactive skill plots (RMSE, MAE, CRPS, spread, log spectral distance),
  variable tables and run provenance, generated at docs build time from JSON
  score exports produced by the new `recipes/eval/scorecard` campaigns
  (FCN3 and Aurora to start)
- Added IEM parsed ASOS/AWOS station observation data source (`IEM_ASOS`)
- Added `IceChunkBackend` IO backend for writing versioned, transactional
  output to an Icechunk repository, with non-blocking writes by default
  (`blocking=True` to opt back into synchronous writes)
- `ZarrBackend` (and `IceChunkBackend`) write/read now use basic slice
  indexing for contiguous coordinate subsets, ~7x faster than the previous
  fancy-indexing path on step-by-step forecast writes
- Added SamudrACE coupled atmosphere-ocean prognostic model (`SamudrACE`) with its
  initial-condition and forcing data sources (`SamudrACEData`, `SamudrACEForcingData`)
- Added `CorrDiffCosmoEra5SDA`, score-based data assimilation (DPS) for the
  CorrDiff-COSMO downscaler
- Added Zarr v3 sharding support to `AsyncZarrBackend`
- Added obstore support to `AsyncZarrBackend` via a new `store` parameter
  (store URL, obstore store, or zarr store)
- Added a working `add_array` plus `__contains__`, `__getitem__`, `__iter__`,
  `__len__`, `store` and `coords` to `AsyncZarrBackend`, matching `ZarrBackend`, and
  `output.io_backend` to the eval recipe to select between them (`async_zarr` is the
  new default)
- Added hyperspectral IR sounder variables (`airs`, `iasi`, `cris`) to
  `NNJAObsSat`, returned as brightness temperature (K) with per-channel
  wavenumbers alongside the existing microwave sensors
- Added Atlas CRPS ensemble prognostic model (`AtlasCRPS`), which generates ensemble
  members from noise conditioned transformer blocks and shares the Atlas autoencoder
- Added `earth2studio.data.utils.table_to_dataframe`, a shared Arrow-to-pandas
  conversion producing fully Arrow-backed (`pd.ArrowDtype`) DataFrames with
  optional dictionary encoding of low-cardinality string columns
- Added `StormScopeMeteoSatEU` European domain satellite nowcasting model

### Changed

- GFS, HRRR, and GEFS GRIB sources now fill unresolved output regions with
  `NaN` instead of zeros or uninitialized memory, making missing index records
  detectable
- `UFSObsConv` and `UFSObsSat` now decode diag files in parallel across a
  persistent spawn-based process pool (new `decode_workers` parameter,
  default `"auto"`); each file is decoded once per request window, frames are
  assembled and time-masked inside the workers, and the fetch falls back to
  serial decode if the workers cannot start. Output is unchanged; a warm
  48-hour HealDA fetch decodes ~2x faster serially and further with workers
- Updated StormCast SDA example to use the `GHCNHourly` data source.
- Vectorized the `NNJAObsSat` IR sounder decode (one NumPy pass per footprint
  instead of per-channel operations; IASI ~7.8x, CrIS ~5.8x faster) and moved
  decode workers to per-batch Arrow tables instead of pickled row dicts
  (~6.2x less accumulation memory, near-zero cross-process serialization cost)
- `NNJAObsSat` output DataFrames now use Arrow-backed dtypes for every column
  across both microwave and IR sensors: floats as `float[pyarrow]`/
  `double[pyarrow]`, times as `timestamp[ns][pyarrow]`, and the `satellite`,
  `variable`, and `class` string columns dictionary-encoded
- `AsyncZarrBackend` now throttles on in flight writes rather than submitted writes, and
  waits for whichever write completes first rather than the oldest.
- Migrated GOES data source from s3fs to obstore; hour-directory listings are
  now async and memoized, so same-hour timestamps share one LIST request
  (~30% faster)
- Migrated GOES GLM data source from s3fs to obstore; listings of complete
  hours are memoized per instance while the current hour is always re-listed
- Migrated Himawari AHI data source from s3fs to obstore with memoized
  minute-directory listings (scans older than an hour)
- Migrated Planetary Computer data sources from `planetary_computer.sign()` +
  httpx streaming to obstore `AzureStore` with the
  `PlanetaryComputerCredentialProvider`, which fetches and renews SAS tokens
  automatically; the `planetary-computer` and `httpx` packages are no longer
  required by the data extra
- `PlanetaryComputerECMWFOpenDataIFS` now downloads only the GRIB messages for
  the requested variables via byte ranges resolved from the item's GRIB index
  asset (~6x faster and ~25-180x less transfer than the previous whole-file
  download, depending on variable count), falling back to whole-file when an
  item has no index asset
- `obstore_fetch_to_cache` gained an opt-in `atomic` mode that publishes cache
  files via temp file + rename, so interrupted or concurrent downloads cannot
  leave a partial file as a poisoned cache entry; used by the Planetary
  Computer sources' fetches. Off by default, leaving the other
  obstore-migrated data sources' cache writes unchanged.
- Migrated GHCNDaily and GHCNHourly data sources to obstore; GHCNDaily
  station-scale requests now fetch per-station parquet files instead of
  global by_year partitions (~25x faster), and their default
  `async_workers` is raised from 16 to 32 since fetches are small,
  latency-bound requests where throughput scales with concurrency
  (roughly halves wall time again for large station lists)
- Migrated JPSS VIIRS, ATMS, and CrIS data sources from s3fs to obstore;
  day-directory listings of completed days are memoized per instance while
  in-progress days are always re-listed, and the CrIS SDR/GEO dual listings
  remain concurrent
- Vectorized the JPSS ATMS BUFR decode (numpy column assembly + Arrow table
  accumulation instead of per-row dicts), roughly halving end-to-end fetch
  time; decoded output is bit-identical to the previous implementation
- JPSS VIIRS HDF5 decode now runs in worker threads (serialized by an HDF5
  lock) so decoding no longer blocks concurrent granule downloads
- JPSS ATMS now decodes each BUFR file as soon as its download completes
  (pipelined with in-flight downloads, one decode per unique file) instead
  of decoding after all downloads finish
- JPSS CrIS granule downloads now fetch large objects as concurrent byte
  ranges (1 MiB x 8 streams per file) instead of one single-stream GET,
  roughly halving fetch time for typical requests
- Migrated ISD, IBTrACS, CFS reforecast, and OPERA data sources from
  fsspec/s3fs to obstore
- CFS reforecast grib decoding now resolves all requested variables in a
  single pass over the file's messages instead of one `pygrib.select` scan
  per variable (~20x faster for full-lexicon requests)
- Consolidated the four identical per-source grib decode helpers
  (`_decode_gfs_grib`, `_decode_hrrr_grib`, `_decode_gefs_grib`,
  `_decode_cfs_grib`) into a shared `decode_grib_message` helper in
  `earth2studio.data.utils`
- Migrated MRMS data source from s3fs to obstore, with memoized day-directory
  listings and threaded, header-based grid decoding
- Migrated NClimGridDaily data source from s3fs to obstore; monthly NetCDF
  files are now downloaded once into the cache and shared across all
  (day, variable) slices instead of being streamed per slice over fsspec
- Updated `DLESyM` and `DLESyMLatLon` default package to provide newer
  CRPS-trained checkpoints used in the AI Weather Quest competition

### Deprecated

- Deprecated the `fs_factory` parameter of `AsyncZarrBackend` in favor of
  `store`; the default local write path no longer uses fsspec

### Fixed

- Fixed intermittent repeated FengWu forecast timesteps by synchronizing ONNX
  Runtime I/O buffers with PyTorch.
- Fixed HRRR GRIB index lookups for total precipitation at lead zero and for
  snow depth, snow cover, and total cloud cover at positive forecast lead
  times.
- Fixed the March 22, 2021 GFS archive cutoff and historical `GFS_FX` total
  precipitation lookups.
- Fixed `lat_weight` returning a small negative weight at the poles in
  float32, which could give NaN under `sqrt`. Weights are now clamped to be non-negative.
- Fixed `SamudrACE` inference being non-reproducible run-to-run: toggling
  `torch.backends.cudnn.benchmark` on and off around each coupled cycle
  re-triggered cuDNN's GPU-timing-based algorithm search every cycle
- Fixed `Aurora.create_iterator` first yield pairing a lead-sliced tensor with
  unsliced coords: `lead_time` kept `[-6h, 0h]` while the tensor held one
  step. Coords are now sliced the same way as FuXi, DLWP and FengWu, so the
  initial condition is yielded at `lead_time=[0h]`
- Fixed `CFS_Reforecast_FX` and `CFS_Reforecast_FX_Flux` pointing at the retired
  NCEI archive path; the reforecast archive moved to
  `https://www.ncei.noaa.gov/oa/prod-cfs-reforecast` with renamed product subdirs
- Fixed `CorrDiffCosmoEra5` loading files from the wrong resolution when cache names
  collided. Cache names now include the resolution.
- Fixed `OPERA` data source returning negative precipitation values (`-99.0 mm/h`
  for `tprate`, `-0.099 m` for `tp01`) for pixels where the radar detected no rain.
  Undetect pixels for RATE and ACRR quantities are now filled with `0.0` instead
  of the reflectivity sentinel `-99.0 dBZ`.
- Fixed `GHCNHourly` station discovery to use the published GHCNh station
  list (`ghcnh-station-list.csv`) instead of the GHCN-Daily station list.
- Fixed `to_time_array` and `fetch_data` silently wrapping timestamps outside the
  `datetime64[ns]` range (roughly 1678-2262) to unrelated dates, which prevented
  workflows such as `run.deterministic` from using the model-year calendars of
  climate emulators (for example the CM4 initial conditions of `SamudrACE`).
  Nanosecond precision is still used whenever the times are representable.
- Fixed `AIFS2` and `AIFS2ENS` assigning time-dependent forcing values to the wrong
  samples when processing multiple batches and initialization times.
- Fixed `AsyncZarrBackend` discarding exceptions raised by non-blocking writes. A write
  future that had already completed was never resulted, so its error was swallowed
- Fixed `AsyncZarrBackend` bugs covering non-blocking write safety, tensor aliasing,
  metadata visibility, coordinate parsing, and shard buffer allocation.
- Fixed Atlas models using incorrect total precipitation accumulation, now models
  correctly use `tp06`.

### Security

- Added `zizmor` static security auditing of GitHub Actions workflows (pre-commit
  hook, `make zizmor` lint step, and a code scanning workflow)

### Dependencies

- Added `obspec>=0.1` core dependency; the shared obstore helpers are typed
  against its vendor-neutral store protocols
- Updated GraphCast and GenCast optional dependencies to use WeatherNext.

## [0.17.0] - 2026-07-30

### Added

- Added GHCN hourly data source (`GHCNHourly`), superseding the deprecated ISD source
- Added EarthMover ERA5 0.25 degree reanalysis data source
- Added EarthMover IFS 0.1 degree data source and forecast source hosted by BrightBand
- Added `async_workers` and `retries` parameters to GFS / GFS_FX, HRRR / HRRR_FX,
  GEFS_FX / GEFS_FX_721x1440, CFS_FX / CFS_FX_Flux and NCAR_ERA5 data sources
- Added shared obstore byte-range helpers (`obstore_store_from_url`,
  `obstore_read_range`, `obstore_fetch_to_cache`) in `earth2studio.data.utils`
- Added dynamical.org analysis and forecast data sources, reading anonymous Icechunk
  repositories: `DynamicalAIFS`, `DynamicalAIFS_ENS`, `DynamicalGFS`, `DynamicalGEFS`,
  `DynamicalHRRR`, `DynamicalMRMS`, `DynamicalGFS_FX`, `DynamicalGEFS_FX`,
  `DynamicalHRRR_FX`, `DynamicalICON_EU_FX`, `DynamicalIFS_ENS`,
  `DynamicalIFS_ENS_FX`,
  `DynamicalAIFS_FX` and `DynamicalAIFSENS_FX`.
- Added Aurora v1.5 deterministic and ensemble model wrapper (`Aurora1p5`, `Aurora1p5Ensemble`)
- Added StormCast CONUS prognostic model (`StormCastCONUS`)
- Added `DataReplay` for replaying `DataSource` and `ForecastSource` data through the
  prognostic iterator interface.
- Added NNJA satellite observation data frame source (`NNJAObsSat`)
- Added StormScope NSRDB solar irradiance (GHI) estimation model (`StormScopeDxNSRDB`)
- Added COSMO-REA downscaling diagnostic model (`CorrDiffCosmoEra5`) for diffusion
  downscaling of ERA5 to COSMO-REA6 (6 km) and COSMO-REA2 (2.2 km).

### Changed

- Renamed `GHCNLexicon` to `GHCNDailyLexicon` for consistency with the new hourly lexicon
- Updated MeteosatFCI reader and lexicon to include all channels.
- Updated StormScope model package to use improved higher resolution checkpoints. Model
  now defaults to using 3 km and 10 minute spatiotemporal resolution, and includes
  predictions for GOES GLM Lightning density.
- Migrated GFS / GFS_FX data sources from s3fs to obstore for index and byte-range
  GRIB fetches; downloads now use bounded concurrency with retry on transient errors
- Migrated the remaining GRIB byte-range data sources (HRRR / HRRR_FX, GEFS_FX /
  GEFS_FX_721x1440, CFS_FX / CFS_FX_Flux, NCAR_ERA5) from s3fs/gcsfs to obstore with
  bounded concurrency and retry on transient errors
- Migrated HTTP-backed GRIB sources (GFS `ncep`, HRRR `nomads`, CFS `nomads`) to
  obstore `HTTPStore` against the NOMADS HTTPS endpoint (GFS `ncep` previously used
  FTP); no fsspec fallbacks remain in the GRIB byte-range sources
- Refactored UFS observation sources (`UFSObsConv`, `UFSObsSat`) onto the shared
  obstore byte-range helpers
- Zarr-reading data sources (`ARCO`, `WB2ERA5` and other WeatherBench 2 sources, and
  the `rx` prescriptive sources) now read via `obstore`-backed zarr stores instead of
  fsspec
- UFS observation sources (`UFSObsConv`, `UFSObsSat`) now tolerate missing diag files
  by warning and skipping instead of erroring
- Updated the OPERA data source to represent undetect values as `-99.0`, while
  retaining `NaN` for no-data values.
- NNJA Obs data source now accepts any time / tolerance rather than 6-hour strides
- Renamed `NomadsGDASObsConv` `max_workers` parameter to `async_workers` for
  consistency with other observation data sources

### Fixed

- Fixed `PrecipitationAFNOv2` and `WindgustAFNO` passing latitude and longitude in
  swapped order to `cos_zenith_angle`, which produced an incorrect solar-zenith-angle
  input channel.
- Fixed incorrect interpolation values at the lower grid edge when an output
  coordinate matched the first input coordinate.
- Corrected the `PrecipitationAFNOv2` docstring: the model predicts precipitation
  accumulated over the following six hours `[t, t+6h]`, not the prior six hours.
- Fixed `DerivedRH` mixed-phase saturation blend clipping the liquid-water fraction
  ratio to 1.2 instead of 1.0 before squaring, which let the effective weight reach
  1.44 and inflated relative humidity above freezing.
- Changed ISD schema `source` type to string since the field is alphanumeric. Enforced
  `float32` dtypes for `lat`, `lon`, `elev`, and `observation`.
- Fixed NNJA observation sources blocking the shared fsspec IO loop with
  CPU-bound PrepBUFR decode work, which stalled concurrent fetches from other
  data sources.
- Fixed ACE2 distributed inference failures caused by nondeterministic variable ordering
  across MPI ranks.
- Improved ACE2ERA5 inference performance by caching yearly forcing values
- Fixed ACE2ERA5 forcing data retrieval for static variables requested across
  multiple times.
- Added CF-convention scale/offset when retrieving JPSS data.

### Dependencies

- Removed `multi-storage-client` from the `data` optional dependency group,
  succeeded by `obstore`
- Added `icechunk>=2.0.0` to the `data` optional dependency group (Python ≥3.12 only)

## [0.16.0] - 2026-06-29

### Added

- Added AIFS 2.0 prognostic model (`AIFS2`) with wave and 10 hPa pressure level support
- Added AIFS 2.0 ensemble prognostic model (`AIFS2ENS`) with stochastic noise injection
- Added U-CAST prognostic model (`UCast`) with 1.5-degree global ERA5
  forecasting support
- Added wave variables to IFS data source for AIFS2 support
- Added NCEP CFSv2 operational forecast data sources for the pressure-level
  `pgbf` and surface-flux `flxf` products (`CFS_FX`, `CFS_FX_Flux`), backed by
  either NOMADS (real-time) or the AWS Open Data mirror (archive)
- Added NCEP CFSv2 6-hourly 9-month reforecast data sources
  (`CFS_Reforecast_FX`, `CFS_Reforecast_FX_Flux`), covering 1981-12-12
  through 2011-03-27 with cycles every 5 days, served from the NCEI HTTPS
  archive
- Added IBTrACS tropical cyclone track DataFrame source (`IBTrACS`)
- Added checkpoint/session utilities and restart support for deterministic,
  diagnostic, and ensemble inference workflows
- Added EUMETNET OPERA European weather radar composite DataSource for DBZH
  reflectivity, rain rate, and 1-hour accumulation (`OPERA`)
- Added support for cumulative variables in ARCO data source
- Added DLESyM-v0-ISCCP-ERA5 climate model

### Changed

- UFS GSI observation sources (`UFSObsConv`, `UFSObsSat`) now fetch from S3 via native
  `obstore` instead of `s3fs` to avoid the Python-GIL bottleneck that caps fsspec's
  concurrent S3 read throughput (~22% faster obs fetch, ~20% HealDA e2e on B200; output unchanged).
- Renamed AIFS runoff and snowfall variables to `ro06` and `sf06` and added six-hour
  accumulated IFS/AIFS data aliases.
- Automatic test skipping for missing optional dependencies via
  `pytest_ignore_collect` hook in `test/conftest.py`

### Fixed

- Fixed ARCO data source `ARCO_TIME_STOP` fallback to 2025-12-31,
  reflecting the most recent available data in the bucket
- Fixed `ZarrBackend` chunk metadata reload to skip coordinate arrays when reopening Zarr stores.

### Dependencies

- Added `obstore>=0.8` for fetching UFS GSI observation data from S3.
- Removed `aifs` and `aifsens` from the `[all]` extra due to dependency conflicts with
  `aifs2` (incompatible anemoi-models versions).

## [0.15.0] - 2026-05-25

### Added

- Added Himawari-8/9 AHI ISatSS L2 Full Disk satellite data source (`HimawariAHI`)
- Added GHCN-Daily global station observation data frame source (`GHCNDaily`)
- Added NNJA conventional (in-situ + GPS RO) observation data source (`NNJAObsConv`)
- Added GOES Geostationary Lightning Mapper L2 LCFA event data source (`GOESGLM`)
- Added real-time GDAS conventional observation data source (`NomadsGDASObsConv`)
- Added `quality` field to `E2STUDIO_SCHEMA` for observation QC markers
- Added Climate in a Bottle tropical cyclone guidance and odds ration example

### Changed

- UFS Satellite Obs source is now the only one that provides the UFS specific
  `channel_index` and general `sensor_index` fields, all other now provide
  `sensor_index` only which can be used to consistently map from UFS to L1 products
- Added `wavenumber` (cm⁻¹) field to all satellite schemas
- Changed `channel_index` to `sensor_index` in `E2STUDIO_SCHEMA`
- Added Orbit-2 precipitation downscaling model
- Disabled Atlas example from documentation build due to slow performance

### Fixed

- Fixed potential `uint16` underflow in UFS channel index expansion
- S3 upload bug in server utilities
- Fixed pres obs from UFS to be Pascal units
- Fixed chunk downloading race condition in file system cache for Zarr data sources
- Fixed 180° longitude misalignment in ECMWF open-data sources for some GRIB files with
  non-standard lon origin

### Dependencies

- Removed nested_asyncio for Python 3.14 compatibility and updated async data sources
- Bumping minimum ecmwf-opendata version to 0.3.29 to resolve IFS data request errors

## [0.14.0] - 2026-04-27

### Added

- Added GenCast 1 degree Mini model
- Added CAMS Global atmospheric composition forecast data source (`CAMS_FX`)
- Added MetOp AMSU-A Level 1B brightness temperature data source (`MetOpAMSUA`)
- Added MetOp AVHRR Level 1B radiance/brightness temperature data source (`MetOpAVHRR`)
- Added JPSS ATMS Level 1 BUFR brightness-temperature data source (`JPSS_ATMS`)
- Added JPSS CrIS FSR Level 1 spectral radiance data source (`JPSS_CRIS`)
- Added MetOp IASI Level 1C infrared brightness temperature data source (`MetOpIASI`)
- Added NClimGrid daily CONUS gridded climate data source (`NClimGridDaily`)
- Added MTG-I FCI Level-1C Full Disk satellite radiance data source (`MeteosatFCI`)

### Fixed

- Fixed source code links in documentation

### Dependencies

- Added `eumdac>=3.1.0` to `data` optional dependency group for EUMETSAT Data Store access
- Moved package dependencies defaults to CUDA 13.0 following torch
- Moving suggested Python version to 3.13
- Pointing physicsnemo to git main source for torch 2.11 compatibility

## [0.13.0] - 2026-03-20

### Added

- Added tropical cyclone tracking recipe with async TempestExtremes integration
- Added NOAA UFS observation dataframe sources for satellite and conventional data
- Added Earth2Studio base schema for dataframe sources
- Added Planetary Computer data source for ECMWF IFS analysis data
- Added accumulated variable support to NCAR ERA5 data source
- Added routine to tile tensors to higher-dimensional tensors
- Added routine to concatenate tensors along specified coordinate dimension
- Added Planetary Computer data source for GOES cloud and moisture imagery
- Added ability to have seperate data and model cache locations via env variables
- Added random dataframe source
- Added base reflectivity to MRMS data source
- Added `fetch_dataframe` utility function
- Added data assimilation model class
- Added equirectangular interpolation data assimilation model
- Added StormCast SDA model
- Added beta serve utils with inference server and client implementations
- Added HealPix data assimilation (HealDA) model
- Added `energy_score` metric for multivariate ensemble forecast verification

### Changed

- Changed available date for ARCO data source to be dynamically updated
- Changed ISD data frame return to master schema
- handshake_coords is now accepting list of dimensions while remaining backwards-compatible
- Updated CBottle infill to mixture of model checkpoints
- Updated GraphCastOperational and GraphCastSmall latitude input / output to be [90,-90]
- Updated GraphCast models to support multiple time inputs, multiple times will be looped not batched
- Renamed `tolerance` parameter in ISD data source to `time_tolerance`

### Removed

- Removed device from cbottle SR load_model api

### Fixed

- Fixed timezone bug in `CBottleVideo` that converted UTC time to local system time
- Bug in cbottle datasource resulting identical samples for multiple samples
- Bug in StormCast loading out-of-date model package, introduced in `5518edecbabee371c824b34f0f2ec269a4d6094f`
- Bug in spherical perturbations which did not use lmax from the SHT transform

### Dependencies

- Added pyarrow explicitly to core dependencies
- Updated CBottle repo to NVlabs location
- Updated Makani dependency hash to later version with pyproject toml fix
- Updated ACE2 dependency hash with setuptools fix
- Updated models using PhysicsNeMo to compliance with `nvidia-physicsnemo>=2.0`

## [0.12.1] - 2026-01-29

### Changed

- Moved cBottle checkpoints to huggingface repo
- Added config.json download for HF models to track downloads

### Dependencies

- Added onnxscript to onnx models to add support for newer torch versions
- Moved lock file / CI system to torch 2.9.1

## [0.12.0] - 2026-01-26

### Added

- Added CorrDiff CMIP6->ERA5 diagnostic model
- Added derived TCWV diagnostic model
- Added verbose option for inference workflows in run.py to toggle off tqdm
- Added Atlas prognostic model
- Added StormScope GOES and MRMS models

### Changed

- Removed AIFS-ENS invariants from model input / outputs and moved into model wrapper
- CDS and NCAR lexica have been updated with variables for AIFS-ENS
- Switch grib reads in HRRR data sources from xarray to pygrib to fix memory leak
- Updated AIFS model to 1.1 checkpoint version
- Updated GFS lexicon to include composite reflectivity
- Moved most data sources from cfgrib to pygrib

### Fixed

- Made tp in HRRR and GFS units m for package consistency
- Fixed batched inference support for AIFS and AIFS ENS

### Dependencies

- Added pygrib to core dependency group
- Moved cfgrib to optional dependency group
- Resolved conflict between AIFS and AIFS ENS groups
- Removed old numcodecs limit

## [0.11.0] - 2025-12-19

### Added

- Added general PlanetaryComputerData source for pulling Planetary Computer STAC assets
- Added ECMWF AIFSENS ensemble prognostic model wrapper
- Added MRMS data source
- Added IFS and IFS-ENS initial state datasources
- Local datasource example
- Added `TimeWindow` datasource wrapper for fetching data at multiple time offsets
- Added NOAA's Integrated Surface Database (ISD) data frame source

### Changed

- Removed tp06 field from Graphcast operational model
- Removed static fields from Graphcast model input / outputs
- Moved StormCast and DLESyM checkpoints to Huggingface
- Change previous IFS, IFS_ENS, AIFS and AIFS_ENS sources to IFS_FX, IFS_ENS_FX, AIFS_FX
  and AIFS_ENS_FX to reflect that they are forecast sources
- Support multiple x, coords pairs in batch function decorator

### Removed

- Removed support for returning multiple samples at once from IFS ENS data sources
- IMERG datasource

### Fixed

- Vertical wind variables in GFS / GEFS to be Pa s-1
- Fixed s3fs datasources to support aiobotocore 3.0 use

### Dependencies

- Removed Aurora-fork option which had a temporary patch for package conflict that is
  resolved in the source aurora package

## [0.10.0] - 2025-11-24

### Added

- Added CMIP6 data source
- Added CBottle Tropical Cyclone guidance diagnostic
- Added CBottle Video prognostic model
- Exposed backend arguments of netcdf/zarr to datasource_to_file signature
- Added vertical wind speed support in GFS
- Added ModelOutputDatasetSource to use written model output to start a new model run
- Added FCN3 noise handling routines
- Added ACE2-ERA5 model and data source
- Added tp06 support to CDS data source
- Added IFS_ENS, AIFS, and AIFS_ENS data sources.
- Added Multi-Storage Client integration into ARCO data source
- Ensemble forecasting with downscaling example

### Changed

- Updated CBottle data source to mixture of experts models, added additional parameters
  to load_model to align with other cBottle models.
- Fixed duplicate geo-potential at surface ids in AIFS, IFS data source and orography
  source, orography is denoted by lower case `z`
- Updated package caching default to None, which will default to true for remote
  packages and false for local packages
- Changed IFS to be a forecast data source.
- InferenceOutputSource can now accept an Xarray Dataset directly as an argument
- InferenceOutputSource returns data consistently in `("time", "lead_time", "variable")`
  order
- Added support for ERA5 model levels and additional variables in ARCO data source
- Changed the HRRR_X and HRRR_Y coordinates of the HRRR data source to match the native
  LCC coordinates
- Updated CorrDiffTaiwan model wrapper to use latest PhysicsNeMo APIs.

### Deprecated

- Added depricated warning for IMERG data source. This will be removed in the next
  release.

### Fixed

- Fixed typo: InferenceOuputSource renamed to InferenceOutputSource
- StormCast ensures that conditioning variables are in the correct order
- NetCDFBackend unit change to ensure timedeltas are correctly decoded by xarray
- GFS data source for early 2021 dates
- Updated corrdiff wrapper for newer physicsnemo performance improvements

### Dependencies

- Dropped support for Python 3.10
- Bumped CBottle (and Earth2Grid) versions
- Capped JAX version, due to numpy 2.0 requirement conflicting with NV PyTorch containers
- Temp limit globus-sdk for intake-esgf
- Added multi-storage client into data dependency group

## [0.9.0] - 2025-08-19

### Added

- Async Zarr IO backend with non-blocking write calls
- Different compression codec support in the ZarrBackend with `zarr_codecs` parameter
- IO performance example
- Unified CorrDiff Wrapper
- Added UV script dependencies to all examples
- New metrics: Brier score, fractions skill score, log spectral distance, mean absolute
  error
- Option to compute error of ensemble mean in rmse and mae
- Added FourCastNet 3 model

### Changed

- Zarr IO Backend now uncompressed by default
- Allow HCBV perturbation to handle constant outputs (like land sea mask, or
  geopotential at surface)
- test/models/dx/test_corrdiff.py is now test/models/dx/test_corrdiff_taiwan.py
- Updated APIs for optional dependency managment utils with improved error messages
- Allow Zarr backends to user datetime and timedelta arrays for Zarr 3.0

### Fixed

- Incorrect datetime utc timezone calculation in SFNO wrapper was fixed.
- DLWP output coords lead_time array to have proper shape
- Fixed data sources using GCFS throwing error at end of script from aiohttp session
  clean up
- Fixed HRRR_FX valid lead time check for date times not on 6 hour interval
- Removed time limits for WB2 climatology data source

### Dependencies

- Adding rich to core dependencies
- Changed torch-harmonics to 0.8.0
- Changed makani to 0.2.1

## [0.8.1] - 2025-07-07

### Changed

- Updated default StormCast package version to 1.0.2

### Fixed

- NGC filesystem from API change in version >=3.158.1 of ngcsdk

### Dependencies

- Removed ngcsdk dependency requirement for public NGC packages

## [0.8.0] - 2025-06-13

### Added

- Added GraphCast operational model (0.25 degree resolution)
- Added Graphcast 1 degree model
- Added SolarRadiationAFNO diagnostic model for predicting surface solar radiation
- Added DataArrayPathList for reading local data using glob patterns or explicit file lists
- Added Climate in a Bottle (cBottle) data source
- Added Climate in a Bottle (cBottle) Infilling diagnostic model
- Added Climate in a Bottle (cBottle) Super Resolution diagnostic model
- Added S2S recipe

### Changed

- In recipes, renamed `requirements.txt` -> `recipe-requirements.txt`

### Fixed

- Fixed NCAR data source lat / lon labels and cache reads
- Fixed FuXi tp06 field input to be mm
- Fixed fsspec async filesystem initialization in data sources
- Fixed bug in GFS_FX forecast source which had lead time fixed at 0

### Dependencies

- Moved NGC SDK to optional dependencies due to it causing slow version resolutions
- Removing upper Python restriction on Rapids install for TC trackers

## [0.7.0] - 2025-05-21

### Added

- Added AIFS model wrapper with state caching functionality for improved performance
- Added two cyclone trackers and related utilities
- Added HENS checkpoint example
- Added Earth2Studio recipes folder, documentation and template
- Added DLESyM and DLESyMLatLon atmosphere and ocean prognostic models
- HENS recipe

### Changed

- Hemispheric centred bred vector perturbation now supports single/odd batch sizes
- Refactored NCAR ERA5 source to have async structure
- Refactored GFS and GFS_FX to have async structure
- Refactored GEFS and GEFS_FX to have async structure
- Refactored HRRR and HRRR_FX to have async structure
- Refactored WB2ERA5 and WB2Climatology for async Zarr 3.0
- Expanded the data source protocol to also include async fetch functions for async
  data sources
- Updated StormCast coords to be HRRR index, output coords still provide lat lon
- Interpolation AFNO model load_model now accepts prognostic model

### Removed

- Removed curvilinear from Random data source

### Fixed

- Fixed the asyncio zarr access in the ARCO data source
- Partially fixed multiple tqdm print outs when using the built in workflows
- Generalized CorrelatedSphericalGaussian to support input tensors of higher dims

### Security

- Remove pickle load from Aurora model with direct numpy array loads

### Dependencies

- Default torch version cuda 12.8

## [0.6.0] - 2025-04-15

### Added

- Hemispheric centred bred vector perturbation from HENS
- Add Aurora model to prognostic models
- Added check_extra_imports util for informative errors when optional dependencies are
  not installed
- Added wind gust AFNO diagnostic model
- Added diagnostic for relative humidity from temperature and specific humidity
- Added diagnostic for relative humidity from temperature and dew point
- Added diagnostic for wind speed magnitude
- Added diagnostic for vapour-pressure deficit
- Added PrecipitationAFNOv2 model for predicting tp06
- Added InterpModAFNO model for temporal interpolation of forecasts
- Python 3.13 support

### Fixed

- Bug in Weather Bench 2 climatology data source with Zarr 3.0

### Dependencies

- Migrated repo / package to uv package manager
- Removed physics-nemo, torch harmonics from base packages to enable CPU install
- Added optional dependency groups for all models
- Added optional dependency groups for other submodules
- Added documentation for build, install and package management for developers
- Migrated build system to hatch
- Moved dev and doc optional dependencies to uv dependency groups

## [0.5.0] - 2025-03-26

### Added

- Add StormCast model to prognostic models
- Interpolation between arbitrary lat-lon grids
- Added hybrid level support to HRRR data source
- Added NCAR ERA5 data source
- Added multidim IO support
- Added forecast data source support to `fetch_data`
- Added stormcast deterministic and ensemble examples
- Added Random_FX as a random forecast data source
- Added interpolation support to run functions
- Added fair CRPS metric
- Added basic coordinate roll support in map_coords

### Changed

- Switched HRRR data source back to AWS grib
- Make source an argument for IFS, default of aws
- Changed CorrDiff output coordinates to actual lat/lon instead of ilat/ilon
- Changed the NetCDF4Backend to use proleptic gregorian calendar for time
- Changed the units assigned from the NetCDF4Backend to hours instead of h

### Fixed

- Fixed bug in prep_data_array that implicitly assumed order of coordinates
- Fixed bug in rank_histogram that assumed broadcastable ensemble dimension
- Fixed spread/skill ratio to actually return spread/skill instead of skill/spread
- Fixed NGC download APIs and public API fetching for model files
- Fixed bug when using HRRR datasource in Jupyter notebooks
- Fixed ARCO for Zarr 3.0 and made proper async running with notebook support
- Fixed WB2 data source for Zarr 3.0 support
- Fixed Zarr IO for Zarr 3.0, for Zarr 3.0 datetime and timedeltas stored as int64
- Fixed CorrDiff and Stormcast for Zarr 3.0 support
- Fixed examples for Zarr 3.0 support updates

### Dependencies

- Updates to multiple dependencies for Python 3.12 support
- Added StormCast to optional dependencies
- Update to physicsnemo version 1.0.0
- Added nest asyncio to data dependencies for async data sources

## [0.4.0] - 2024-12-12

### Added

- Added NCEP data store to GFS data source for real-time forecast apps

### Changed

- Set zarr chunks for lead time to size 1 in examples.
- Updated HRRR tp to be hourly accumulated (Grib index 090)
- Added tp to GFS_FX datasource (not supported by GFS)
- Moved HRRR data source to Zarr datastore on S3

### Removed

- Removed `available` function from CDS datasource

### Dependencies

- Moving several ECMWF dependencies to optional
- Adding minimum version for numpy
- Bump minimum CDS API version for new API
- Moving unique data packages to optional deps
- Removed Herbie as dependency

## [0.3.0] - 2024-09-24

### Added

- Forecast datasource API
- GFS forecast datasource
- GEFS (0.5deg and 0.25deg) forecast datasource
- HRRR forecast datasource
- Support for private NGC model packages

### Changed

- Refactored ARCO datasource to use asyncio
- Updated NetCDF4 and Zarr IO to take kwargs for root storage objects allowing better
  control over storage behavior. Breaking changes to NetCDF4 init API.
- Changed the `da` property to DataSetFile and DataArrayFile to no longer be a property
  and moved xr_args to object instantiator.
- Improved map_coords to handle slices and indentical coords more efficiently; removed
  unused ignore_batch argument.

### Removed

- Removed tp06 from ARCO, use WB2 instead

### Fixed

- Fixed caching of data sources to be controlled with `EARTH2STUDIO_CACHE` env var

### Dependencies

- Restrict torch_harmonics version to >=0.5.0, <0.7.1
- Removed specific ONNX version requirement, newer ORT-gpu versions appear to operate
  fine with CUDA 12

## [0.2.0] - 2024-07-23

### Added

- Built in diagnostic workflow
- Basic diagnostic example
- Batch dimension userguide
- Parallel inference example
- Perturbation method section in userguide
- WeatherBench Climatology and ERA5 data source
- Added `datasource_to_file` utility function
- Add lagged ensemble perturbation method
- Add ACC and CRPS metrics
- Added the ability to reload zarr and netcdf backends
- Added the ability to read from an IOBackend
- Add spread/skill ratio
- Added FuXi weather model
- Added rank histogram
- Added reduction_dimensions as required property in statistics
  and metrics API.
- Added Lexicon and Automodel userguide
- Added an 'output_coords' method to Statistics and Metrics.
- Added IMERG data source

### Changed

- Changed utility function `extract_coords` to `split_coords`
- Batched coordinate arrays now use `np.empty(0)` instead of `np.empty(1)`
- Improving user guide layout and developer documentation
- Updated perturbation methods API `PerturbationMethod` -> `Perturbation`.
  These now generate noise and apply it to the input tensor.
- Removed original `Perturbation` class
- Updated SFNO coordinates to include optional batch dimension.
- NetCDF reads are now mode='r+' instead of 'w'.
- Change 'input_coords' and 'output_coords' for models from a property to methods.
  'output_coords' accepts an input coordinates to determine the corresponding outputs.
- Updated Package to use WholeFileCacheFileSystem. Extend package API to open and
  resolve. Deprication warning added to get.

### Fixed

- Enable version switch in documentation site
- Longitude coordinates of precip and climatenet diagnostic models
- Fixed pressure levels of IFS datasource to include all available

### Dependencies

- Bump Modulus required version to 0.6.0
- PyUpgrade pre-commit hook for Python 3.10
- Removed boto3
- Added ruamel.yaml, torch-harmonics, tensorly and tensorly-torch
  as option deps for SFNO

## [0.1.0] - 2024-04-22

### Added

- Initial Release of earth2studio
