# IO agent guide

Storage backends for gridded tensors and tabular observations/results.
Paths below are repository-relative; local interfaces ship with the Python package.
Follow `CONTRIBUTING.md` and `docs/userguide/developer/style.md`; sign off commits.

## Interface and implementation

- Start with `earth2studio/io/base.py`: `IOBackend` and `FrameIOBackend` protocols.
- `IOBackend` requires `add_array(template)`, `write(x)`, `flush()`, and `close()`;
  templates and fields are DataArrays. Reading and dictionary access are optional.
- `FrameIOBackend` uses `add_table(FrameSchema)` and frame writes; repeated identical
  schemas are a no-op. Writes accumulate per `(time, ensemble)` until flushed.
- Validate full writes before storage changes; support labelled subsets or document
  restrictions and raise `ValueError` for unsupported subsets. Require full unlabelled axes.
  Preserve inputs and copy payloads before returning from async writes.
- `flush()` makes writes visible; `close()` is idempotent and prevents further writes.
- Reuse `earth2studio/io/utils.py` array planning, indexing, and output-template helpers.
- Use `earth2studio/io/xarray.py` as a minimal array-backend template, `zarr.py` for
  persistent arrays, or `parquet.py` for frames; inheritance is optional.

## Adding a backend

- Implement `earth2studio/io/<name>.py`; export it in `earth2studio/io/__init__.py`.
- Keep storage-specific behavior in the backend and shared planning in `io/utils.py`.
- Use existing dependencies where possible. For optional libraries, follow
  `docs/userguide/developer/dependency.md`: guarded imports, `OptionalDependencyFailure`,
  and `@check_optional_dependencies()` at the dependency boundary.
- Use an actual declared extra; Icechunk currently uses `data`, not an `io` extra.
- Add type hints and NumPy-style public docstrings; copy the project's SPDX header.

## Docs and tests

- Component guide: `docs/userguide/components/io.md`.
- Contract: `docs/specs/E2S-10_IO_SPEC.md`; register the API in the autosummary block
  in `docs/modules/io.md`. Example: `examples/07_misc/03_io_performance.py`.
- Keep backend-specific tests in one `test/io/test_<name>.py`, including failures
  and round trips; extend that file rather than creating scenario-specific modules.
- Cover coordinate/subset writes, array creation, device/dtype behavior, and persistence
  where supported; use temporary storage and existing fixtures.
- Register optional test requirements in `test/conftest.py` when needed.
- Also register gridded backends in the existing `test/io/test_io_contract.py` matrix;
  keep new backend-specific scenarios in the one item test file.
- Run `uv run pytest test/io/test_<name>.py` in the configured project environment.
- Run `uv run pre-commit run --files <changed-paths>` before submitting.
