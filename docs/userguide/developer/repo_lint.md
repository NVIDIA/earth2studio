# Lint Rules

These are Earth2Studio's own lint checks, style guides and style rules. They add
to ruff and mypy, enforcing project conventions that general linters cannot express.

```bash
make lint-repo
```

The CI lint job runs this command. To check only files changed relative to a
branch, use `uv run --no-project python test/_lint/lint.py --changed origin/main`;
use `--list` to show the available rules.

## Rules

| ID     | Name                    | Rule                                                  |
| ------ | ----------------------- | ----------------------------------------------------- |
| E2S101 | `model-import-boundary` | Model wrappers import only shared base/utils modules. |
| E2S102 | `data-import-boundary`  | Data sources import only shared data helpers.         |
| E2S201 | `no-test-comments`      | Test files use names or docstrings, not comments.     |
| E2S202 | `no-public-varargs`     | Public functions do not accept `*args`/`**kwargs`.    |
| E2S301 | `suppression-codes`     | `type: ignore` and `noqa` name suppressed codes.      |

## Exceptions

Inline suppression is not supported. Each rule may have a
`test/_lint/exceptions/<ID>.toml` file:

- `[[exception]]` entries waive a single finding by `key` and require a `reason`.
- `[baseline]` maps a path to its allowed number of existing findings. Counts may
  only decrease; after fixing findings, run `lint.py --update-baseline`.

Stale exceptions, and baselines higher than current counts, fail the run.

## Adding a Rule

Add a module under `test/_lint/e2s_lint/rules/` containing a `Rule` subclass
decorated with `@register`. Give it the next free `E2Sxxx` ID, a kebab-case name,
a one-line summary and file globs. Implement `check_file` for checks on single
files, which run in parallel and are cached. Implement `check` for checks that
span the repository. Add tests to `test/_lint/test_lint_framework.py` and a row to
the table above.
