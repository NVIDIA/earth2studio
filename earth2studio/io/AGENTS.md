# IO

Storage backends for gridded DataArrays and tabular results.

- Interface: [base.py](base.py) — `IOBackend`, `FrameIOBackend`.
- References: [Xarray](xarray.py), [Zarr](zarr.py), [Parquet frames](parquet.py).
- Skill file: [forecast workflow][skill] (usage; no dedicated IO creation skill).
- Spec files: [IO contract][spec].
- Documentation: [IO guide](../../docs/userguide/components/io.md).
- API docs: update autosummary in [io.md](../../docs/modules/io.md).
- Development: add `<name>.py`; export in [__init__.py](__init__.py).
  Reuse [planners](utils.py); guard optional imports. Icechunk uses `data` extra.
- Requirements: validate before writes; preserve inputs; close idempotently.
  Frame rows accumulate per key before flush; rewriting a flushed key replaces its rows.
  Transactional flush exposes writes within the transaction; other readers need commit.
- Tests: one `test_<name>.py` in [test/io](../../test/io/); subsets, round trips, lifecycle.
  Gridded backends also join the [shared contract matrix](../../test/io/test_io_contract.py).
- Run: `uv run pytest test/io/test_<name>.py` (repository root).

[skill]: ../../skills/earth2studio-deterministic-forecast/SKILL.md
[spec]: ../../docs/specs/E2S-10_IO_SPEC.md
