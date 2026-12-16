# Assimilation

Combine background and observations. Source paths below are local; others repo-relative.

- Interface: `base.py` — independent/stateful. References: `interp.py`, `sda_stormcast.py`.
- Declare every slot's DataArray signature or `FrameSchema`, including optional observations.
- Pass `None` only at execution, where the model documents optional observations.
- Stateful initialization yields first analysis. Save history/RNG in state; preserve inputs.
- Add `<name>.py`; export in `__init__.py`. Thin wrappers reuse existing loaders.
- Guard optional imports; extras usually `da-<name>`. Update lockfile/install metadata.
- Recipe: `skills/earth2studio-create-assimilation/SKILL.md`.
- Spec: `docs/specs/E2S-07_DA_MODEL_CONTRACT_SPEC.md`.
- API: autosummary in `docs/modules/models_da.md`.
- One test file per model/wrapper: `test/models/da/test_da_<name>.py`.
- Test observation effects, coordinates, state/RNG, devices. No separate conformance suite.
- Keep weight tests there; mark `package`. Optional test dependencies: `test/conftest.py`.
- Run: `uv run --extra <extra> pytest test/models/da/test_da_<name>.py`.
  Enable weight/slow cases with `--package`/`--slow`.
