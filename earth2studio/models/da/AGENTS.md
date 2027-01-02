# Assimilation

Models combining background states and observations into analyses.

- Interface: [base.py](base.py) — independent/stateful assimilation protocols.
- References: [Interp](interp.py) (independent), [StormCast SDA](sda_stormcast.py) (stateful).
- Skill file: [create assimilation][skill].
- Spec files: [assimilation contract][spec].
- Documentation: [assimilation guide](../../../docs/userguide/components/data_assimilation.md).
- API docs: update autosummary in [models_da.md](../../../docs/modules/models_da.md).
- Development: add `<name>.py`; export in [__init__.py](__init__.py); reuse wrapped loaders.
  Guard imports; extras usually `da-<name>`. Update lockfile and [install options][install].
- Requirements: declare every slot's DataArray signature or `FrameSchema`.
  Optional observations accept `None` only at execution where documented.
  Stateful initialization yields first analysis; preserve inputs and save history/RNG in state.
- Tests: one `test_da_<name>.py` in [test/models/da](../../../test/models/da/) per model/wrapper.
  Cover observations, coordinates, state/RNG, devices; no separate conformance suite.
  Keep weight tests there; mark `package`; register [optional dependencies][test-deps].
- Run: `uv run --extra <extra> pytest test/models/da/test_da_<name>.py` (repository root).
  Enable weight/slow cases with `--package`/`--slow`.

[skill]: ../../../skills/earth2studio-create-assimilation/SKILL.md
[spec]: ../../../docs/specs/E2S-07_DA_MODEL_CONTRACT_SPEC.md
[install]: ../../../docs/userguide/about/install_options.yml
[test-deps]: ../../../test/conftest.py
