# Data

Analysis, forecast, and observation sources returning DataArrays or DataFrames.

- Interface: [base.py](base.py) — analysis, forecast, ensemble, DataFrame protocols.
- References: [GFS](gfs.py), [ARCO ERA5](arco.py), [IEM ASOS DataFrames](iem.py).
- Skill file: [create datasource][skill].
- Spec files: [fetch contract][spec], [time statistics][statistics].
- Documentation: [data source guide](../../docs/userguide/components/datasources.md).
- API docs: update autosummaries in [analysis](../../docs/modules/datasources_analysis.md),
  [forecast](../../docs/modules/datasources_forecast.md),
  or [DataFrame sources](../../docs/modules/datasources_dataframe.md).
- Development: add `<name>.py`; export in [__init__.py](__init__.py); preserve `_gdal` order.
  Add/export [lexicon](../lexicon/); guard imports; update `data` extra and lockfile.
- Requirements: preserve requested labels, order, units; reuse [helpers](utils.py).
  Async cache cleanup belongs in `fetch`; see [OISST](oisst.py).
- Tests: one `test_<name>.py` in [test/data](../../test/data/); mock network, test cache/errors.
  Lexicons: [test/lexicon](../../test/lexicon/). Mark network cases `live`;
  register optional dependencies in [conftest.py](../../test/conftest.py).
- Run: `uv run --extra data pytest test/data/test_<name>.py --live=none` (repository root).

[skill]: ../../skills/earth2studio-create-datasource/SKILL.md
[spec]: ../../docs/specs/E2S-05_FETCH_DATA_SPEC.md
[statistics]: ../../docs/specs/E2S-03_TIME_STATISTICS_SPEC.md
