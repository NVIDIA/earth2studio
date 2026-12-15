# Prognostic model agent guide

Forecast models advance weather/climate states and expose autoregressive iteration.
Paths below are repository-relative; local interfaces ship with the Python package.
Follow `CONTRIBUTING.md` and `docs/userguide/developer/style.md`; sign off commits.

## Interface and implementation

- Interface: `earth2studio/models/px/base.py` (`PrognosticModel`).
- Follow `skills/earth2studio-create-prognostic/SKILL.md` and its reference templates.
- Required methods: `input_coords`, `forcing_coords`, `output_coords`, `default_sources`,
  `__call__`, `initialize`, `step`, `create_iterator`, and `to`.
- Public fields/signatures are DataArrays; never materialize signature `.values`.
  Use fixed named slot parameters, ordered tuples for multiple slots, and `state` last.
- `initialize` computes the first forecast plus explicit continuation state; `step`
  replays without mutating inputs/state. Iterators yield forecasts only, never the IC.
- Static forcing lacks `lead_time` and is initialization-only; send dynamic forcing
  each step. Declare relative input history and advance from the final input lead.
- Reuse `coord_array`, handshakes, `.e2s.to_torch()`, and `from_torch` at numerical boundaries.
  Preserve borrowed buffers; dynamic axes are declared leading prefixes, not wildcards.
- Defaults recommend sources; inference never fetches. Declare boolean `stochastic`;
  stochastic models isolate RNG with `set_rng(seed, reset=True)` and save it in state.
- Reuse batching/coordinate utilities; `PrognosticMixin` is optional support, not a
  required base class. Check its behavior against the model's rollout requirements.
- Use `earth2studio/models/px/fcn.py` as a packaged-model reference.
- For a minimal explicit execution contract, see `earth2studio/models/px/persistence.py`.

## Adding a model

- Implement `earth2studio/models/px/<name>.py`; export alphabetically in `__init__.py`.
- Packaged models use `AutoModelMixin`, `load_default_package()`, and `load_model(package)`.
  Resolve assets through `Package`, use `Package.default_cache("<name>")`, and pin revisions.
- Load weights on CPU, set evaluation mode, and register normalization/static tensors
  as buffers; handle non-Torch device state explicitly in `to(...)` where needed.
- Give each packaged model a named optional extra, even if empty; include it in `all`
  only when compatible. Update `uv.lock` and `docs/userguide/about/install_options.yml`.
- Guard actual optional imports using `OptionalDependencyFailure` and
  `@check_optional_dependencies()`; see `docs/userguide/developer/dependency.md`.
- Add type hints, NumPy-style docstrings, and the project's SPDX header.

## Docs and tests

- Guide/spec: `docs/userguide/components/prognostic.md`,
  `docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md`; prefer current interfaces over migration notes.
- Register API autosummaries in `docs/modules/models_px.md` and installation `api_refs`.
- Example: `examples/08_extend/01_custom_prognostic.py`.
- Keep all tests for a new model in one `test/models/px/test_<name>.py`, including
  mocked inference and real-weight cases; do not split tests by scenario.
- Cover coordinates, invalid inputs, batch/device behavior, one-step forecasts, and
  iterator rollout; mark downloaded-weight tests `package` and expensive tests `slow`.
- Include `check_prognostic_contract` alongside numerical tests in that same file.
- Register optional test requirements in `test/conftest.py`.
- Run `uv run --extra <extra> pytest test/models/px/test_<name>.py`; add `--package`
  and `--slow` only when those resources are available.
- Run `uv run pre-commit run --files <changed-paths>` before submitting.
