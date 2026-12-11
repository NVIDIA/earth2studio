# FourCastNet 3 agent

Run FCN3 forecasts with a shell-capable coding assistant: Claude Code, Codex,
OpenCode, Pi, or another client. The assistant reads `AGENTS.md`, calls the Python
tools, and analyzes saved output.

| File | Purpose |
| --- | --- |
| `AGENTS.md` | Forecast workflow and scientific constraints |
| `main.py` | Importable tools and CLI: `about`, `plan`, `run`, `inspect` |
| `pyproject.toml` | Dependencies against the containing Earth2Studio checkout |
| `deploy/openshell/` | Sample data/checkpoint access policy and sandbox setup |
| `test/` | Contract checks and opt-in GPU smoke test |

## Setup

Use Python 3.13 and compatible CUDA libraries. Budget an **80 GB GPU** per FCN3's
repository guidance. The first forecast downloads Hugging Face model assets and
ARCO ERA5 initial conditions.

From this directory:

```bash
export FORCE_CUDA_EXTENSION=1
uv sync --group build
```

This recipe uses the containing checkout and its Makani/torch-harmonics source
pins. See the [install guide](../../../docs/userguide/about/install.md) for CUDA
setup. Set `EARTH2STUDIO_CACHE` to a writable cache directory outside the source
tree to reuse downloads.

## Start

Launch your configured assistant in this directory and ask:

> Read AGENTS.md and README.md. Plan a 24-hour FCN3 forecast initialized at
> 2024-01-01 00:00 UTC, saving t2m, u10m, and v10m, with two members and seed 42.
> Run it in outputs/example and inspect the results.

Explicitly reading the instructions works across clients regardless of their
automatic file discovery. For sandboxed execution, see the
[OpenShell setup](deploy/openshell/README.md).

The tools also work directly from a terminal. Discovery and planning need only
the Python standard library:

```bash
python main.py about
python main.py plan --time 2024-01-01T00:00:00Z --hours 24 \
  --members 2 --seed 42 --variables t2m u10m v10m --output outputs/example
uv run --no-sync python main.py run --time 2024-01-01T00:00:00Z --hours 24 \
  --members 2 --seed 42 --variables t2m u10m v10m --output outputs/example
uv run --no-sync python main.py inspect outputs/example
```

`plan` validates the request and estimates uncompressed storage; it does not
check remote data availability or GPU capacity. `run` executes synchronously in
one process. Commands return JSON on stdout, diagnostics on stderr, and a nonzero
exit code on error. Each run requires a new output directory.

Defaults: 24 hours, one member, seed 0, batch size 1, `cuda:0`, and
`t2m u10m v10m`. Times without an offset mean UTC. The source is ARCO ERA5.

## Outputs

- `manifest.json`: request, seed, batching, expected leads, run state, timestamps,
  and runtime versions/device on success.
- `forecast.zarr`: native-unit fields on the global 721 × 1440 grid. Dimensions
  are `time, lead_time, lat, lon`, plus `ensemble` for multiple members.

Forecasts advance in six-hour steps and include initialization: a 24-hour run
has five leads. Saving fewer variables reduces storage; inference still uses
all 72 global fields. FCN3 is stochastic even for one member. Ensembles use
identical initial conditions and internal model noise; reproducibility requires
fixed seed, batching, software, and hardware.

Analyze only runs marked `complete`. Failed or interrupted runs retain partial
stores; killed processes may leave `running`. There is no resume support.
`inspect` checks that completed output metadata opens, without scanning values.
Reuse saved data for plots and statistics:

```python
import xarray as xr

ds = xr.open_zarr("outputs/example/forecast.zarr", consolidated=False)
```

Keep generated scripts and products under the ignored `outputs/` directory.

## Tests

```bash
python -m unittest discover -s test -v
# Real six-hour forecast: downloads data/weights and requires the GPU.
FCN3_SMOKE=1 uv run --no-sync python -m unittest discover -s test -v
```

The smoke test checks output dimensions, two lead times, and finite `t2m` values.
It removes temporary output and retains download caches.
