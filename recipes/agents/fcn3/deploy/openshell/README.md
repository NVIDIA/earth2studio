# OpenShell setup

[`Dockerfile`](Dockerfile) provides CUDA, Python 3.13, uv, and the FCN3 recipe.
It also installs Matplotlib and Cartopy for user-requested maps and output analysis.
Start with the [host prerequisites](../../README.md#1-install-prerequisites).
OpenShell supplies the sandbox runtime; its CLI and gateway run on the host.
[`policy.yaml`](policy.yaml) allows public weather data and pinned FCN3 downloads
using the [0.1.12 policy schema][schema]. Build and GPU sandbox execution still
need end-to-end validation.

## Build the image

From the **Earth2Studio repository root**, build with the container engine used by
your gateway:

```bash
docker build --target opencode -t earth2studio-fcn3:dev \
  -f recipes/agents/fcn3/deploy/openshell/Dockerfile .
```

The `runtime` target contains the forecast tools; `opencode` adds OpenCode 1.19.5.
Use `--target runtime -t earth2studio-fcn3:runtime` for another assistant's base.
Both run as non-root `agent` in `/sandbox/earth2studio/recipes/agents/fcn3`.
For a remote gateway, push the built image to a registry it can pull from.

The build runs `uv sync --group build`, installing the checkout's FCN3 dependencies
in `/opt/venv` and compiling torch-harmonics with CUDA. It includes import and CPU
contract checks. Dependencies resolve at build time; retain the built image/digest
for repeatable runs. Weights and initial conditions download on the first forecast.
The image bundles Natural Earth 110m coastlines and borders under `/opt/cartopy`
and checks headless map rendering at build time. Use explicit 110m features when
plotting; automatic Cartopy scale selection can request unbundled map assets.

The CUDA development image is substantial even though the recipe setup is small.
An NVIDIA driver compatible with CUDA 13 and an approximately 80 GB GPU are needed
for inference. Tune compilation with `--build-arg MAX_JOBS=1` or target a specific
GPU with `--build-arg TORCH_CUDA_ARCH_LIST=9.0` (H100).

`python` and `uv run --no-sync python` use the preinstalled environment. Download
caches are inside the recipe's `.cache/`; the image disables Hugging Face Xet,
implicit tokens, and telemetry. If changing `PYTHON_VERSION`, update the policy's
binary glob to match the real executable:

```bash
docker run --rm earth2studio-fcn3:dev \
  python -c 'import os, sys; print(os.path.realpath(sys.executable))'
```

OpenShell injects CA trust variables for Python/HTTP clients. Preserve them and
verify `obstore` downloads through the proxy. Configure the assistant's model and
inference access through your OpenShell provider; the data policy covers downloads.

## Start and connect

From the **FCN3 recipe directory** on a host with an active OpenShell gateway and
GPU support:

```bash
openshell policy lint deploy/openshell/policy.yaml
openshell sandbox create --name fcn3 --gpu \
  --from earth2studio-fcn3:dev \
  --policy deploy/openshell/policy.yaml -- opencode
openshell sandbox connect fcn3
```

Attach your configured provider with `--provider NAME` on `sandbox create`.
Replace `opencode` with `/bin/bash` for direct Python tools, or with an assistant
installed in a derived image. OpenShell replaces the image's `CMD`, so pass the
command explicitly. In the assistant terminal, ask
it to read `AGENTS.md` and give it a forecast request from the
[recipe README](../../README.md#3-work-with-your-agent).

## Allowed downloads

| Destination | Scope | Methods |
| --- | --- | --- |
| `storage.googleapis.com` | Public ARCO ERA5 bucket | GET, HEAD |
| `s3.us-east-1.amazonaws.com` | NOAA GFS bucket, `gfs.*` objects | GET, HEAD |
| `nomads.ncep.noaa.gov` | GFS production directory | GET, HEAD |
| `huggingface.co` | Pinned FCN3 files and metadata | GET, HEAD; metadata POST |
| `us.aws.cdn.hf.co` | Exact checkpoint, land-mask, and orography objects | GET, HEAD |

ARCO accepts encoded object-key slashes for `obstore`. GFS rules cover the
checkout's default AWS path-style endpoint and NCEP source; the current FCN3 CLI
uses **ARCO ERA5 only**. Remove GFS rules when unused.

The Hugging Face revision is `76ef0c60237e458b33196ba027134e27f3fc4538`, matching
`FCN3.load_default_package()`. The allowed POST is `HfFileSystem`'s read-only
`paths-info` lookup. CDN paths were observed in December 2026; changing the model
revision or download client may require updated rules.

## Verify access

Check the installed tools without downloading model assets:

```bash
openshell sandbox exec -n fcn3 --no-login-shell -- uv --version
openshell sandbox exec -n fcn3 --no-login-shell -- python main.py about
openshell sandbox exec -n fcn3 --no-login-shell -- \
  python -c 'import torch; print(torch.cuda.is_available())'
```

Inspect effective rules and proxy logs:

```bash
openshell policy get fcn3 --full
openshell logs fcn3 --since 10m --source sandbox
```

Attached providers add rules; gateway policy can override the sandbox policy.
For an existing sandbox, merge changes into its base policy, then apply with
`openshell policy set fcn3 --policy adapted-policy.yaml --wait`.

Run the recipe's opt-in smoke test inside the sandbox to check actual ARCO,
Hugging Face, and GPU execution. Confirm a Python request to
`https://huggingface.co/api/models/gpt2` produces `policy_denied` in proxy logs.
An upstream 404 is not a policy denial. Use logged hosts, paths, and executable
names to diagnose blocked downloads.

[schema]: https://docs.nvidia.com/openshell/v0.1.12/how-it-works/policies/schema
