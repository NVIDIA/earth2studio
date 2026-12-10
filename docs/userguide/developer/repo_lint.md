# Lint Rules

Project-specific style checks run with `make lint` locally and in the CI Lint job.
To run only these checks:

```bash
make lint-repo
```

| ID | Style rule |
| --- | --- |
| E2S101 / E2S102 | Model and data-source import boundaries. |
| E2S201 | Use names or docstrings instead of test comments. |
| E2S202 | No `*args` / `**kwargs` in public functions. |
| E2S301 | Name suppressed codes in `type: ignore` / `noqa`. |

Add checks as `@register`-decorated `Rule` subclasses in `test/_lint/e2s_lint/rules/`;
use `check_file` for cached per-file checks or `check` for repository-wide checks.
Add tests in `test/_lint/test_lint_framework.py`. Reasoned exceptions and existing-debt
baselines live in `test/_lint/exceptions/<ID>.toml`; inline suppression is unsupported.
Run `uv run --no-project python test/_lint/lint.py --help` for options.
