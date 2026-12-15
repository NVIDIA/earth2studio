# Run and pipeline agent guide

Execution runners perform work items; pipelines schedule campaigns and manage output.
Paths below are repository-relative; local interfaces ship with the Python package.
Follow `CONTRIBUTING.md` and `docs/userguide/developer/style.md`; sign off commits.

## Interface and implementation

- Start with `earth2studio/run/runner.py` for runners and `run/pipeline.py` for orchestration.
- `Runner` requires `supports_member_batching`, `to`, `output_coords(final_lead_time)`,
  `data_requests(item)`, and `run_item(item)`; yields map stable stream names to fields/frames.
- `data_requests`: `()` means no requests, `None` means unknown in advance. Separate
  streams for different grids/cadences; fields and allocation-free signatures are DataArrays.
- `Scorer` lives in `pipeline.py`; `LeadReduction` in `reduce.py`. Both use item lifecycle
  methods `begin_item`, `update`, `finish_item`; reductions also declare output coordinates.
- Keep per-item execution in runners, output lifecycle in internal `run/output.py`,
  work/progress helpers in `run/work.py`, and lead-time reductions in `run/reduce.py`.
- Bind models/data sources at runner construction; fetch item-specific data in `run_item`.
- Reuse shared fetching, field mapping, initial-condition, RNG, and timestep helpers.
- Coupled runners belong in `earth2studio/coupling`, not this package.

## Adding execution behavior

- Implement the closest runner/pipeline contract rather than a separate execution loop.
- Export new public tools from `earth2studio/run/__init__.py` and update `__all__`;
  pipelines accept protocol-compatible objects without a runner registry.
- Preserve coordinates, stream schemas, work-item identity, and seed policy on resume.
  Work items cannot repeat `(time, member)` or mix deterministic and ensemble items.
- Pipelines mark progress after flush/scoring, rerun interrupted items, and close backends
  even on failure. Put distributed collectives in matched pipeline synchronization hooks.
- Model iterators yield forecasts only; runners publish eligible initial conditions.
  `map_field` selects coordinates, not regrids. Current stock runners accept one input slot.
- Stochastic models seed per work item; use `member_batch=1` for regrouping reproducibility.
- Keep annotation-only optional libraries under `TYPE_CHECKING`; guard genuine optional
  runtime dependencies using `docs/userguide/developer/dependency.md`.
- Add type hints, NumPy-style docstrings, and the project's SPDX header.

## Docs and tests

- Execution guide: `docs/userguide/components/execution.md`.
- Spec: `docs/specs/E2S-11_EXECUTION_CONTRACT_SPEC.md`; prefer current code over draft notes.
- Register API autosummaries in `docs/modules/workflows.md`.
- Examples: `examples/01_getting_started/01_deterministic_workflow.py` and
  `examples/01_getting_started/04_checkpoint_restart.py`.
- Keep all tests for a new runner/workflow item in one `test/run/test_<item>.py`;
  extend the existing item file for fixes instead of creating scenario-specific files.
- Use small/mock models and in-memory IO for fast tests; cover output coordinates,
  work-item batching, seed reproducibility, errors, and resume/distribution as applicable.
- Follow `test/run/test_deterministic.py` and `test/run/test_pipeline.py` for patterns.
- Register optional test requirements in `test/conftest.py` when needed.
- Run `uv run pytest test/run/test_<item>.py` in the configured project environment.
- Run `uv run pre-commit run --files <changed-paths>` before submitting.
