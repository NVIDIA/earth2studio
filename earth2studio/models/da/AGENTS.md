# Data assimilation model agent guide

Assimilation combines background states with observations to produce analysis states.
Paths below are repository-relative; local interfaces ship with the Python package.
Follow `CONTRIBUTING.md` and `docs/userguide/developer/style.md`; sign off commits.

## Interface and implementation

- Interfaces live in `earth2studio/models/da/base.py`; select the independent or
  stateful assimilation contract before implementing the wrapper.
- Follow `skills/earth2studio-create-assimilation/SKILL.md` and its reference templates.
- Independent models require `stochastic`, `set_rng`, `__call__`, `input_coords`,
  `output_coords`, `default_sources`, and `to`; deterministic `set_rng` is a no-op.
- Stateful models also require `forcing_coords`, `initialize`, `step`, and `create_iterator`.
  A background input or caller-owned time loop alone does not imply statefulness.
- Slots mix DataArray signatures and `FrameSchema`; retain optional observation slots
  as `None`. Frame time windows/attrs are model-specific; never materialize signatures.
- Initialization computes the first analysis; iterators have no IC/`None` priming yield.
  Explicit state holds history/statics/RNG; replayable steps preserve inputs and state.
  Resupply required dynamic forcing rather than silently reusing it.
- Reuse coordinate/numerical helpers; see `earth2studio/models/da/interp.py` for an
  independent model and `sda_stormcast.py` for stateful execution.
- Thin wrappers should delegate package loading to the wrapped model; see
  `earth2studio/models/da/sda_stormcastconus.py`.

## Adding an assimilation model

- Implement `earth2studio/models/da/<name>.py`; export it from `__init__.py`.
- Add optional dependencies only as needed; existing DA extras use `da-<name>` and
  can reuse another model's extra. Update `uv.lock` and installation metadata.
- Guard optional imports using `OptionalDependencyFailure` and
  `@check_optional_dependencies()`; reference the actual declared extra name.
  See `docs/userguide/developer/dependency.md` for the dependency pattern.
- For packaged weights, reuse `AutoModelMixin`/`Package` or the wrapped model loader;
  resolve pinned assets through the package cache and register static tensors as buffers.
- Add type hints, NumPy-style docstrings, and the project's SPDX header.

## Docs and tests

- Guide/spec: `docs/userguide/components/data_assimilation.md`,
  `docs/specs/E2S-07_DA_MODEL_CONTRACT_SPEC.md`.
- Register API autosummaries in `docs/modules/models_da.md`; for extras, update installation
  notes and `api_refs` in `docs/userguide/about/install_options.yml`.
- Example: `examples/05_data_assimilation/01_stormcast_sda.py`.
- Keep all tests for each new model/wrapper in one `test/models/da/test_da_<name>.py`.
  Extend that file for new scenarios; keep it independently collectable.
- Cover background/observation validation, analysis coordinates, batch/device behavior,
  and state/iterator behavior where applicable; use existing model-specific tests.
- Keep DA assertions in native model tests rather than adding a conformance framework.
- Register optional test requirements in `test/conftest.py`; mark real-weight tests
  `package` and expensive tests `slow`.
- Run `uv run --extra <extra> pytest test/models/da/test_da_<name>.py`; add
  `--package`/`--slow` for resource-dependent cases.
- Run `uv run pre-commit run --files <changed-paths>` before submitting.
