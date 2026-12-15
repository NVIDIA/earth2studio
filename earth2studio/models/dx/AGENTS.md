# Diagnostics

Transform fields into derived products. Source paths below are local; others repo-relative.

- Interface: `base.py` — `DiagnosticModel`. Minimal reference: `derived.py`.
- Public fields/signatures: DataArrays. Validate coordinates without reading signature values.
- Return one output directly, multiple as tuple. Preserve inputs; isolate stochastic RNG.
- Add `<name>.py`; export in `__init__.py` and `__all__`.
- Packaged weights: `AutoModelMixin`, `Package`, pinned assets, named extra, guarded imports.
- Update `uv.lock` and `docs/userguide/about/install_options.yml` for extras.
- Recipe: `skills/earth2studio-create-diagnostic/SKILL.md`.
- Spec: `docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md`.
- API: autosummary in `docs/modules/models_dx.md`.
- One test file: `test/models/dx/test_<name>.py`; numerics plus `check_diagnostic_contract`.
- Keep weight tests there; mark `package`. Optional test dependencies: `test/conftest.py`.
- Run: `uv run pytest test/models/dx/test_<name>.py`; select extras with `uv run --extra <extra>`.
  Enable weight/slow cases with `--package`/`--slow`.
