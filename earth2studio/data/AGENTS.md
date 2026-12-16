# Data

Fetch analysis, forecasts, observations. Source paths below are local; others repo-relative.

- Interface: `base.py` — analysis, forecast, ensemble, DataFrame protocols.
- Return DataArrays or schema-compatible frames. Preserve requested labels, order, units.
- Reuse input, cache, retry, statistics helpers. Async cache cleanup belongs in `fetch`.
- Add `<name>.py`; export in `__init__.py`. Preserve early `_gdal` import.
- Map names/units in `earth2studio/lexicon/<name>.py`; export lexicon too.
- Guard optional imports; add dependencies to `data` extra; update `uv.lock`.
- Recipe: `skills/earth2studio-create-datasource/SKILL.md`. Reference: `oisst.py`.
- Spec: `docs/specs/E2S-05_FETCH_DATA_SPEC.md`.
- API autosummaries under `docs/modules/`: `datasources_analysis.md`,
  `datasources_forecast.md`, or `datasources_dataframe.md`.
- One source test file: `test/data/test_<name>.py`; mock network, test cache/errors/order.
- Lexicon tests: `test/lexicon/test_<source>_lexicon.py`. Mark network cases `live`.
- Optional test dependencies: `test/conftest.py`.
- Run: `uv run --extra data pytest test/data/test_<name>.py --live=none`.
