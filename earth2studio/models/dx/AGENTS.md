# Diagnostic model agent guide

Diagnostics transform model fields into derived variables, grids, or diagnostic products.
Paths below are repository-relative; local interfaces ship with the Python package.
Follow `CONTRIBUTING.md` and `docs/userguide/developer/style.md`; sign off commits.

## Interface and implementation

- Interface: `earth2studio/models/dx/base.py` (`DiagnosticModel`).
- Follow `skills/earth2studio-create-diagnostic/SKILL.md` and its reference templates.
- Required methods: `__call__`, `input_coords`, `output_coords`, `default_sources`, `to`.
  Use fixed named input slots; return one output directly or multiple outputs as an
  ordered tuple. There is no forcing/rollout API.
- Public fields/signatures are DataArrays; never materialize signature `.values`.
  `output_coords` validates variables/grid without field reads and preserves leading axes.
- Reuse `coord_array`, handshakes, `.e2s.to_torch()`, and `from_torch`; preserve borrowed
  inputs. `batch_func` supports a single DataArray input, not generic multi-slot batching.
- Diagnostics may consume temporal axes. Declare concrete grids before output planning;
  empty spatial axes are not wildcards. Return `None` from `default_sources` if unknown.
- Declare `stochastic`; stochastic models implement isolated `set_rng` streams without
  changing global RNG. Use `earth2studio/models/dx/derived.py` as a small reference.

## Adding a diagnostic

- Implement `earth2studio/models/dx/<name>.py`; export alphabetically in `__init__.py`
  and maintain its explicit `__all__` for the new public model.
- Simple derived diagnostics usually need no extra. Packaged/generative models get a
  named extra, even if empty; add it to `all` only when compatible and update `uv.lock`.
- For packaged weights, use `AutoModelMixin`, `load_default_package()`, and
  `load_model(package)` with `Package.resolve(...)`, a named cache, and pinned revisions.
- Load weights on CPU, set evaluation mode, register static tensors as buffers,
  and handle non-Torch device state explicitly where needed.
- Guard actual optional imports using `OptionalDependencyFailure` and
  `@check_optional_dependencies()`; see `docs/userguide/developer/dependency.md`.
- Add type hints, NumPy-style docstrings, and the project's SPDX header.

## Docs and tests

- Guide/spec: `docs/userguide/components/diagnostic.md`,
  `docs/specs/E2S-06_MODEL_CONTRACT_SPEC.md`; prefer current interfaces over migration notes.
- Register API autosummaries in `docs/modules/models_dx.md`; for extras, update installation
  notes and `api_refs` in `docs/userguide/about/install_options.yml`.
- Example: `examples/08_extend/02_custom_diagnostic.py`.
- Keep all tests for a new diagnostic in one `test/models/dx/test_<name>.py`, including
  mocked inference and optional real-weight cases; do not split tests by scenario.
- Cover numerical results, input/output coordinates, invalid inputs, batching, and
  device transfer. Mark downloaded-weight cases `package` and expensive cases `slow`.
- Include `check_diagnostic_contract` alongside numerical tests in that same file.
- Register optional test requirements in `test/conftest.py` when needed.
- Run `uv run pytest test/models/dx/test_<name>.py`, adding `--extra <extra>` before
  `pytest` for optional models and `--package`/`--slow` for resource-dependent cases.
- Run `uv run pre-commit run --files <changed-paths>` before submitting.
