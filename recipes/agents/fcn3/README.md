# FourCastNet 3 agent

An agent specializing in **FourCastNet 3 (FCN3) medium-range weather forecasting**
with Earth2Studio. It can:

- Plan and run GPU inference for a single trajectory or stochastic ensemble.
- Inspect forecasts and explain variables, valid times, and ensemble statistics.
- Adapt outputs to your needs: regional subsets, unit conversions, derived fields,
  point time series, and dataset exports.
- Create maps and plots with **Cartopy and Matplotlib**, reusing saved forecasts.

The assistant reads `AGENTS.md` and uses Python tools and scripts. The workflow is
portable across Claude Code, Codex, OpenCode, Pi, and other shell-capable clients;
the supplied image includes OpenCode. Initial conditions currently use ARCO ERA5.

## 1. Install prerequisites

For the OpenShell setup, use a Linux NVIDIA GPU host and install:

| Requirement | Purpose and installation |
| --- | --- |
| Docker Engine 28+ with Buildx | [Install Docker][docker]; builds and runs the image |
| NVIDIA GPU driver | [Install the driver][driver]; must support CUDA 13 |
| NVIDIA Container Toolkit | [Install the toolkit][toolkit] and enable [CDI][cdi] for GPU access |
| OpenShell CLI and gateway | [Install OpenShell][openshell]; launches and manages the sandbox |
| LLM provider credentials | [Configure a provider][providers] for the coding assistant |

Budget an **80 GB GPU** per FCN3's repository guidance and disk space for the CUDA
image, model assets, weather data, and outputs. Docker builds the software image;
OpenShell runs on the host and launches that image with GPU and policy controls.
Python 3.13, uv, Earth2Studio, and plotting dependencies are installed **inside the
image** during the build.

After following the Docker, driver, and toolkit installation links, check:

```bash
docker version
docker buildx version
nvidia-smi
nvidia-ctk cdi list
```

Install OpenShell using its official installer, which also starts a local gateway:

```bash
curl -LsSf https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh | sh
openshell status
openshell gateway info
```

Select the Docker compute driver as described in the installation guide. Confirm
the gateway is connected/authenticated and Docker CDI support is available before
creating a GPU sandbox. Restart the gateway if CDI was enabled after it started.

## 2. Build and launch

From the **Earth2Studio checkout root**:

```bash
docker build --target opencode -t earth2studio-fcn3:dev \
  -f recipes/agents/fcn3/deploy/openshell/Dockerfile .

openshell policy lint recipes/agents/fcn3/deploy/openshell/policy.yaml
openshell sandbox create --name fcn3 --gpu \
  --from earth2studio-fcn3:dev \
  --policy recipes/agents/fcn3/deploy/openshell/policy.yaml \
  --provider YOUR_PROVIDER_NAME -- opencode
```

Replace `YOUR_PROVIDER_NAME` with your configured provider and select its model in
OpenCode. The launch opens the agent terminal in the recipe directory. Reconnect
later with `openshell sandbox connect fcn3`. The first forecast downloads Hugging
Face model assets and ARCO ERA5 initial conditions. See the
[deployment guide](deploy/openshell/README.md) for image targets, policy details,
and verification. The image build and GPU sandbox still need end-to-end validation.

### Local Python setup

To run outside the sandbox, use Python 3.13, uv, and a CUDA 13 development
environment. From this recipe directory:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --torch-backend cu130 \
  'torch==2.11.0' 'setuptools>=70' 'ninja>=1.11.1.4'
export FORCE_CUDA_EXTENSION=1
uv sync --group build
uv run --no-sync python -c \
  "import PIL, torch, torch_harmonics.disco._C; print(torch.__version__, PIL.__version__)"
```

Bootstrap Torch and build tools before sync; torch-harmonics builds without
isolation. The verification should report Torch `2.11.0+cu130` and Pillow `>=13`.
This recipe uses the containing checkout and its Makani/torch-harmonics source
pins. See the [install guide](../../../docs/userguide/about/install.md) for CUDA
setup. Set `EARTH2STUDIO_CACHE` to a writable cache directory outside the source
tree to reuse downloads.

## 3. Work with your agent

In the agent terminal, ask:

> Read AGENTS.md and README.md. Plan a five-day FCN3 forecast initialized at
> 2024-01-01 00:00 UTC, saving t2m, u10m, and v10m, with one member and seed 42.
> Run it in outputs/example and inspect the results. Then make a temperature map
> over Europe at day three, in Celsius, with 110m coastlines, and save it as a PNG.

Follow up with requests such as:

> Use the same forecast to plot temperature and wind speed at the nearest grid
> cell to Paris. Export the time series as CSV and explain the units.

Or:

> Change the map extent and color scale, and export a regional NetCDF subset.

The assistant writes postprocessing scripts and saves derived products under
`outputs/`, preserving the original forecast. New plots and exports reuse the
saved data; a new initialization or a longer forecast horizon requires new inference.

Explicitly reading the instructions works across clients regardless of their
automatic file discovery. For sandboxed execution, see the
[OpenShell setup](deploy/openshell/README.md).

## Python tools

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

The image uses Matplotlib's headless `Agg` backend and includes Natural Earth
**110m coastlines and borders** for offline Cartopy maps. Higher-resolution map
assets must be included in the image or explicitly allowed by the download policy.
Retrieve results on the host with:

```bash
openshell sandbox download fcn3 outputs/example ./fcn3-results
```

## Recipe files

| File | Purpose |
| --- | --- |
| `AGENTS.md` | Forecast and postprocessing instructions |
| `main.py` | Importable tools and CLI: `about`, `plan`, `run`, `inspect` |
| `pyproject.toml` | Forecast and plotting dependencies |
| `deploy/openshell/` | CUDA/uv Dockerfile, download policy, and sandbox setup |
| `test/` | Contract checks and opt-in GPU smoke test |

## Tests

```bash
python -m unittest discover -s test -v
# Real six-hour forecast: downloads data/weights and requires the GPU.
FCN3_SMOKE=1 uv run --no-sync python -m unittest discover -s test -v
```

The smoke test checks output dimensions, two lead times, and finite `t2m` values.
It removes temporary output and retains download caches.

[docker]: https://docs.docker.com/engine/install/
[driver]: https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/
[toolkit]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
[cdi]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html
[openshell]: https://docs.nvidia.com/openshell/latest/about/installation
[providers]: https://docs.nvidia.com/openshell/latest/how-it-works/providers/overview
