# IO

Store gridded DataArrays and tabular results. Source paths below are local; others repo-relative.

- Interface: `base.py` — `IOBackend`, `FrameIOBackend`.
- Arrays: `add_array`, `write`, `flush`, `close`. Frames: `add_table` replaces `add_array`.
- Frame rows accumulate per key before flush; rewriting a flushed key replaces its rows.
- Transactional flush exposes writes within the transaction; other readers need commit.
- Reuse `utils.py` planners. Validate before writing; preserve inputs; close idempotently.
- Copy patterns: `xarray.py`, `zarr.py`, `parquet.py`.
- Add `<name>.py`; export in `__init__.py`. Guard optional imports; Icechunk uses `data` extra.
- Spec: `docs/specs/E2S-10_IO_SPEC.md`.
- Guide: `docs/userguide/components/io.md`.
- API: add autosummary entry in `docs/modules/io.md`.
- One backend test file: `test/io/test_<name>.py`. Cover subsets, round trips, lifecycle.
- Gridded backends: also join existing `test/io/test_io_contract.py` matrix.
- Run: `uv run pytest test/io/test_<name>.py`.
