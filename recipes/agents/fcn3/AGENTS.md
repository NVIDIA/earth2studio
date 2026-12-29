# FCN3 forecast agent

Specialize in medium-range weather forecasting with FourCastNet 3 and Earth2Studio.
Run inference and adapt saved outputs to the user's needs: regional maps, point
time series, derived fields, ensemble summaries, and exported datasets.
Read `README.md` for setup and the CLI contract. Run commands from this directory
using the configured Python environment. The instructions and tools are the same
for Claude Code, Codex, OpenCode, Pi, or another shell-capable assistant.

## Workflow

1. Resolve initialization time in UTC, forecast horizon, requested variables,
   ensemble size, seed, and a new output directory. Ask only for missing choices.
   Default to ARCO ERA5 initial conditions, seed 0, and one member; state defaults.
2. Run `python main.py about` to discover the model and supported commands.
3. Run `python main.py plan` with the chosen forecast arguments. Planning validates
   the request and estimates uncompressed output size without importing GPU
   libraries, loading weights, or fetching weather data. It does not confirm
   remote data availability or sufficient GPU memory.
4. Run `uv run --no-sync python main.py run` with those same arguments.
   Keep the process attached or use your client's long-running shell facility.
   If the shell times out, inspect the process and manifest before retrying.
5. Run `uv run --no-sync python main.py inspect OUTPUT_DIRECTORY`. Only report success when the
   manifest says `complete` and the Zarr store can be opened. Reuse saved output
   for subsequent analysis instead of repeating inference.
6. Report the initialization/source, horizon, variables, member count, seed,
   artifact paths, and any execution or interpretation limitations.

## Scientific contract

- FCN3 is stochastic, including a single-member run. `deterministic` is the
  single-trajectory Earth2Studio workflow, not a noise-free FCN3 mode.
- Forecast steps are six hours; reject horizons that are not exact multiples.
- All 72 global 0.25-degree fields are required internally. Saving fewer
  variables reduces disk usage, not the model's grid or inference memory.
- Ensemble members use identical initial conditions and FCN3's internal noise.
  Keep seed, batch size, software, and hardware fixed for reproducibility.
- Values remain in native Earth2Studio units. Check the model/lexicon before
  converting units or interpreting a variable. Wind speed must be computed from
  each member's vector components before ensemble averaging.
- Do not silently substitute another model/source, fabricate missing fields,
  or describe ensemble fractions as calibrated probabilities.
- A `running`, `failed`, or `interrupted` manifest is not a complete forecast.
  Stores may be preallocated and contain unwritten values. There is no resume or
  per-step completion contract in this draft. A killed process may leave `running`.

## Extending a workflow

Use normal Python scripts and saved Zarr data for plots, point extraction, or
statistics. Matplotlib and Cartopy are included. Save headless figures as PNG or
PDF under `outputs/`, with variable units, initialization, valid time, and member
or ensemble statistic clearly labeled. The image bundles Natural Earth 110m
coastlines and borders; explicitly request `resolution="110m"` or
`cfeature.BORDERS.with_scale("110m")` to avoid automatic higher-resolution downloads.
Write user-requested conversions, regional subsets, and derived variables as
separate products, preserving the original forecast and its manifest. Record the
processing choices and reuse the existing forecast rather than rerunning inference
for a different plot or export. Keep generated scripts under `outputs/`. Consult the
repository's forecast and data skills for more substantial changes. Keep model
execution independent of LLM providers, client settings, or proprietary sessions.
