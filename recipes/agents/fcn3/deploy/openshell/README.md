# OpenShell setup

[`policy.yaml`](policy.yaml) allows Python to download public weather data and
the pinned FCN3 checkpoint through OpenShell's HTTPS proxy. It uses the
[0.1.12 policy schema][schema]. A container image must be built separately;
the policy has been linted but not tested end-to-end in a sandbox.

## Prepare the image

The example below assumes an image named `earth2studio-fcn3:dev` containing:

- The checkout at `/sandbox/earth2studio`, with the FCN3 environment and CUDA
  libraries installed using the [recipe setup](../../README.md#setup).
- Your configured coding assistant, with image `WORKDIR` set to
  `/sandbox/earth2studio/recipes/agents/fcn3`.
- Writable `EARTH2STUDIO_CACHE` and `HF_HOME` directories inside the sandbox
  working directory; adjust filesystem policy paths for other locations.

Set these environment variables in the image for anonymous HTTP downloads:

```bash
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
```

Update every `binaries.path` in the policy to the image's real Python executable:

```bash
python -c 'import os, sys; print(os.path.realpath(sys.executable))'
```

The sample uses `/usr/local/bin/python3.13`. Rules also apply to descendants of
that executable. Configure Python and `obstore` to trust OpenShell's injected CA.
Configure the assistant's inference access through an OpenShell provider.

## Start and connect

From the FCN3 recipe directory on a host with an active OpenShell gateway and GPU
support, using the prepared image and adapted policy:

```bash
openshell policy lint deploy/openshell/policy.yaml
openshell sandbox create --name fcn3 --gpu \
  --from earth2studio-fcn3:dev \
  --policy deploy/openshell/policy.yaml -- opencode
openshell sandbox connect fcn3
```

Replace `opencode` with your installed assistant's command. In its terminal, ask
it to read `AGENTS.md` and give it a forecast request from the
[recipe README](../../README.md#start).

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
