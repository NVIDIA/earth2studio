# Data source agent guide

Fetch analysis, forecast, and observation data into standard Earth2Studio representations.
Paths below are repository-relative; local interfaces ship with the Python package.
Follow `CONTRIBUTING.md` and `docs/userguide/developer/style.md`; sign off commits.

## Interface and implementation

- Protocols live in `earth2studio/data/base.py`; select the analysis, forecast, or
  DataFrame interface that matches the source.
- Analysis calls `(time, variable)` return DataArrays ordered `[time, variable, ...]`;
  forecast calls `(time, lead_time, variable)` return `[time, lead_time, variable, ...]`.
  Explicit ensemble `member` requests add a leading `ensemble` axis in request order.
- Async sources expose `fetch`; DataFrame sources expose Arrow `SCHEMA` and `fields`
  selection. Use Earth2Studio names/units and preserve requested times and field order.
- Named `lead_time`/`member` parameters drive fetch dispatch; wrappers declare
  `is_forecast`/`is_ensemble`. When selecting a different stored timestamp, optionally
  record it as an auxiliary coordinate while preserving the requested timestamp label.
- Follow `skills/earth2studio-create-datasource/SKILL.md` and its reference templates.
- Use `earth2studio/lexicon/<name>.py` for remote names and unit conversions;
  reuse `E2STUDIO_VOCAB` and the observation schema before defining new entries.

## Adding a source

- Implement `earth2studio/data/<name>.py`; export source and lexicon alphabetically
  from their `__init__.py` files. Preserve the early `_gdal` import in data exports.
- Prefer shared obstore/download/cache utilities over new storage clients.
- Normalize with `prep_data_inputs`/`prep_forecast_inputs`; see `data/oisst.py` for
  async/device behavior and `data/gfs.py` for native temporal statistics.
- Reuse `_sync_async`, concurrency, retry, and cache helpers for asynchronous fetching;
  clean temporary caches in `fetch` using `try/finally`.
- For eligible regular-cadence sources, reuse `plan_statistics`/`reduce_statistics`
  and lexicon capability declarations rather than adding a statistics-label parser.
- Put source-specific optional dependencies in the `data` extra and update `uv.lock`.
  Follow `docs/userguide/developer/dependency.md` for guarded imports and
  `@check_optional_dependencies()`; importing the data package must remain possible.
- Add type hints, NumPy-style docstrings, and the project's SPDX header.

## Docs and tests

- Guides: `docs/userguide/components/datasources.md`, `docs/userguide/advanced/lexicon.md`.
- Specs: `docs/specs/E2S-05_FETCH_DATA_SPEC.md` and `E2S-03_TIME_STATISTICS_SPEC.md`.
- Register API autosummaries in `docs/modules/datasources_analysis.md`,
  `datasources_forecast.md`, or `datasources_dataframe.md`; helpers go in `utils_all.md`.
- Example: `examples/08_extend/03_custom_datasource.py`.
- Keep all tests for a new source in one `test/data/test_<name>.py`; include its
  scalar/batched inputs, coordinate ordering, conversions, and invalid inputs.
  Lexicons have their own component file: `test/lexicon/test_<source>_lexicon.py`.
- Test cache behavior and forecast lead times or observation schemas where relevant;
  mock remote services for fast tests; mark network tests `pytest.mark.live(timeout=...)`.
- Register optional test requirements in `test/conftest.py` when needed.
- Run from repository root: `uv run --extra data pytest test/data/test_<name>.py --live=none`.
  Enable network tests with `--slow --live=all` and required external credentials.
- Run `uv run pre-commit run --files <changed-paths>` before submitting.
