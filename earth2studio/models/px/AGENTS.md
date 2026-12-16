# Prognostics

Forecast models advancing weather states through explicit rollout.

- Interface: [base.py](base.py) — `PrognosticModel`.
- References: [Persistence](persistence.py) (minimal), [FCN](fcn.py) (packaged).
- Skill file: [create prognostic][skill].
- Spec files: [model contract][spec].
- Documentation: [prognostic guide](../../../docs/userguide/components/prognostic.md).
- API docs: update autosummary in [models_px.md](../../../docs/modules/models_px.md).
- Development: add `<name>.py`; export in [__init__.py](__init__.py).
  Packaged weights: [AutoModelMixin](../auto/mixin.py), pinned assets, guarded imports, named extra.
  Update lockfile and [install options](../../../docs/userguide/about/install_options.yml).
- Requirements: DataArray fields/signatures; preserve inputs; never read signature values.
  Initialize first forecast plus state; iterators yield forecasts only; resupply dynamic forcing.
  Declare `stochastic`; isolate RNG and save continuation state.
- Tests: one `test_<name>.py` in [test/models/px](../../../test/models/px/);
  numerics plus `check_prognostic_contract`. Keep weight tests there; mark `package`.
  Register optional dependencies in [conftest.py](../../../test/conftest.py).
- Run: `uv run --extra <extra> pytest test/models/px/test_<name>.py` (repository root).
  Enable weight/slow cases with `--package`/`--slow`.

[skill]: ../../../skills/earth2studio-create-prognostic/SKILL.md
[spec]: ../../../docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md
