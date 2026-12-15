# Prognostics

Advance weather states. Source paths below are local; others repo-relative.

- Interface: `base.py` — `PrognosticModel`. Minimal reference: `persistence.py`.
- Public fields/signatures: DataArrays. Never read signature values or mutate inputs.
- `initialize` returns first forecast plus state; `step` resumes. Iterators yield forecasts only.
- Declare `stochastic`; isolate RNG and save continuation state. Resupply dynamic forcing.
- Add `<name>.py`; export in `__init__.py`.
- Packaged weights: `AutoModelMixin`, `Package`, pinned assets, named extra, guarded imports.
- Update `uv.lock` and `docs/userguide/about/install_options.yml` for extras.
- Recipe: `skills/earth2studio-create-prognostic/SKILL.md`.
- Spec: `docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md`.
- API: autosummary in `docs/modules/models_px.md`.
- One test file: `test/models/px/test_<name>.py`; numerics plus `check_prognostic_contract`.
- Keep weight tests there; mark `package`. Optional test dependencies: `test/conftest.py`.
- Run: `uv run --extra <extra> pytest test/models/px/test_<name>.py`.
  Enable weight/slow cases with `--package`/`--slow`.
