# Run

Runners execute items; pipelines orchestrate campaigns. Source paths local; others repo-relative.

- Interfaces: `runner.py` (`Runner`), `pipeline.py` (`Scorer`), `reduce.py` (`LeadReduction`).
- Bind models/sources at construction; fetch in `run_item`. Yield named field/frame streams.
- Keep stream names/schema stable. Separate grids/cadences into separate streams.
- Tabular `FrameSchema`: include `lead_time`; omit `time`/`ensemble` (pipeline adds them).
- Reuse `output.py`, `work.py`, `_fields.py`. Coupled runners belong in `earth2studio/coupling`.
- Preserve resume/seed behavior; mark progress after flush/scoring; close outputs on failure.
- Export additions in `__init__.py` and `__all__`.
- Spec: `docs/specs/E2S-11_EXECUTION_CONTRACT_SPEC.md`; current interfaces override draft notes.
- Guide: `docs/userguide/components/execution.md`.
- API: autosummary in `docs/modules/workflows.md`.
- One item test file: `test/run/test_<item>.py`; use tiny models and in-memory IO.
- Cover coordinates, seeds, errors, resume. References: `test_runner.py`, `test_pipeline.py`
  under `test/run/`.
- Run: `uv run pytest test/run/test_<item>.py`.
