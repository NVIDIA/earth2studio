# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

FROM node:22-bookworm-slim AS node

# Match the CUDA development base used by Earth2Studio's test image.
FROM nvcr.io/nvidia/cuda-dl-base:26.03-cuda13.2-devel-ubuntu24.04 AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /uvx /usr/local/bin/

ARG PYTHON_VERSION=3.13.13
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0;10.0;12.0+PTX"
ARG MAX_JOBS=2
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libeccodes-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN uv python install "${PYTHON_VERSION}"

# Build from the repository root; the recipe's editable source is ../../.. .
WORKDIR /sandbox/earth2studio
COPY pyproject.toml README.md LICENSE AGENTS.md ./
COPY earth2studio/ ./earth2studio/
COPY skills/ ./skills/
COPY docs/ ./docs/
COPY recipes/agents/fcn3/ ./recipes/agents/fcn3/
WORKDIR /sandbox/earth2studio/recipes/agents/fcn3
RUN uv venv --python "${PYTHON_VERSION}" /opt/venv \
    && uv pip install --python /opt/venv/bin/python --torch-backend cu130 \
        'torch==2.11.0' 'setuptools>=70' 'ninja>=1.11.1.4' \
    && FORCE_CUDA_EXTENSION=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
        MAX_JOBS="${MAX_JOBS}" uv sync --python "${PYTHON_VERSION}" --group build \
    && uv cache clean

ENV PATH="/opt/venv/bin:${PATH}" \
    UV_NO_SYNC=1 \
    UV_PYTHON_DOWNLOADS=never \
    HOME=/home/agent \
    EARTH2STUDIO_CACHE=/sandbox/earth2studio/recipes/agents/fcn3/.cache/earth2studio \
    HF_HOME=/sandbox/earth2studio/recipes/agents/fcn3/.cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MPLBACKEND=Agg \
    CARTOPY_DATA_DIR=/opt/cartopy

# Bundle basic coastlines/borders so maps need no extra sandbox network access.
RUN python -c "from pathlib import Path; import cartopy; from cartopy.io import shapereader; cartopy.config['data_dir'] = Path('/opt/cartopy'); shapereader.natural_earth('110m', 'physical', 'coastline'); shapereader.natural_earth('110m', 'cultural', 'admin_0_boundary_lines_land')"

# Fail the build on missing Python/CUDA extensions without downloading weights.
RUN python -c "import torch, makani, torch_harmonics.disco._C; from earth2studio.models.px import FCN3; assert torch.version.cuda and torch.version.cuda.split('.')[0] == '13', torch.version.cuda"
RUN python -c "import PIL; assert int(PIL.__version__.split('.')[0]) >= 13, PIL.__version__"
RUN groupadd --gid 1500 agent \
    && useradd --uid 1500 --gid agent --create-home --shell /bin/bash agent \
    && chown -R agent:agent /sandbox/earth2studio/recipes/agents/fcn3
USER agent
RUN python -m unittest discover -s test -v
RUN python -c "import cartopy.crs as ccrs; import matplotlib.pyplot as plt; ax = plt.axes(projection=ccrs.PlateCarree()); ax.coastlines(resolution='110m'); plt.savefig('/tmp/fcn3-map.png')" \
    && rm /tmp/fcn3-map.png
# OpenShell replaces CMD; supply the desired command after `sandbox create --`.
CMD ["/bin/bash"]

# Optional interactive client; `--target runtime` keeps the image harness-neutral.
FROM runtime AS opencode
USER root
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/ /usr/local/lib/node_modules/
ARG OPENCODE_VERSION=1.19.5
RUN node /usr/local/lib/node_modules/npm/bin/npm-cli.js install --global --no-audit \
        "opencode-ai@${OPENCODE_VERSION}" \
    && rm -rf /root/.npm
USER agent
RUN opencode --version
CMD ["opencode"]
