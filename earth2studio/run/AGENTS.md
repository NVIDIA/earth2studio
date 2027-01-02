# Run

Runners execute work items; pipelines schedule campaigns and manage output.

- Interface: [runner.py](runner.py) (`Runner`), [pipeline.py](pipeline.py) (`Scorer`),
  [reduce.py](reduce.py) (`LeadReduction`); no `base.py`.
- References: [PrognosticRunner/DiagnosticRunner](runner.py), [Pipeline](pipeline.py).
- Skill file: [forecast workflow][skill] (usage; no dedicated runner creation skill).
- Spec files: [execution contract][spec].
- Documentation: [execution guide](../../docs/userguide/components/execution.md).
- API docs: update autosummary in [workflows.md](../../docs/modules/workflows.md).
- Development: export in [__init__.py](__init__.py) and `__all__`;
  reuse [output](output.py), [work](work.py), [field helpers](_fields.py).
  Coupled runners belong in [coupling](../coupling/).
- Requirements: fetch in `run_item`; keep stream names/schemas stable.
  Tabular `FrameSchema`: include `lead_time`; pipeline adds `time`/`ensemble`.
  Preserve resume/seeds; record progress after flush/scoring; close outputs on failure.
- Tests: one `test_<item>.py` in [test/run](../../test/run/); tiny models, in-memory IO.
  Cover coordinates, seeds, errors, resume; see [pipeline tests](../../test/run/test_pipeline.py).
- Run: `uv run pytest test/run/test_<item>.py` (repository root).

[skill]: ../../skills/earth2studio-deterministic-forecast/SKILL.md
[spec]: ../../docs/specs/E2S-11_EXECUTION_CONTRACT_SPEC.md
