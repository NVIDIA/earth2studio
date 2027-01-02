# Diagnostics

Models transforming fields into derived variables, grids, or products.

- Interface: [base.py](base.py) — `DiagnosticModel`.
- References: [Derived](derived.py) (minimal), [PrecipAFNO](precipitation_afno.py) (packaged).
- Skill file: [create diagnostic][skill].
- Spec files: [model contract][spec].
- Documentation: [diagnostic guide](../../../docs/userguide/components/diagnostic.md).
- API docs: update autosummary in [models_dx.md](../../../docs/modules/models_dx.md).
- Development: add `<name>.py`; export in [__init__.py](__init__.py) and `__all__`.
  Packaged weights: [AutoModelMixin](../auto/mixin.py), pinned assets, guarded imports, named extra.
  Update lockfile and [install options](../../../docs/userguide/about/install_options.yml).
- Requirements: DataArray fields/signatures; preserve inputs; never read signature values.
  Return one output directly, multiple as tuple; isolate stochastic RNG.
- Tests: one `test_<name>.py` in [test/models/dx](../../../test/models/dx/);
  numerics plus `check_diagnostic_contract`. Keep weight tests there; mark `package`.
  Register optional dependencies in [conftest.py](../../../test/conftest.py).
- Run: `uv run pytest test/models/dx/test_<name>.py` (repository root).
  Select extras with `uv run --extra <extra>`; enable weight/slow cases with `--package`/`--slow`.

[skill]: ../../../skills/earth2studio-create-diagnostic/SKILL.md
[spec]: ../../../docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md
