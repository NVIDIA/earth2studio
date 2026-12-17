# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# %%
"""
Running StormCast-CONUS Inference
==================================

Basic StormCast-CONUS inference workflow for the full Continental United States.

This example demonstrates how to run a single-member forecast using
StormCast-CONUS, a generative convection-allowing model at 3 km resolution over
the full CONUS HRRR domain. For details about the model see

 - https://arxiv.org/abs/2408.10958

In this example you will learn:

- How to instantiate StormCast-CONUS from a model package
- Creating an HRRR initial-condition data source and a GFS forecast conditioning source
- Running a forecast with [`earth2studio.run.Pipeline`][earth2studio.run.Pipeline], which also fetches the model's conditioning
- Post-processing and plotting composite reflectivity and 2-m temperature
"""

# /// script
# dependencies = [
#   "torch==2.13.0", # Match NATTEN wheel
#   "natten==0.21.7+torch2130cu132",
#   "earth2studio[data,stormcast-conus] @ git+https://github.com/NVIDIA/earth2studio.git",
#   "cartopy",
#   "matplotlib",
#   "numpy",
# ]
#
# [tool.uv]
# find-links = ["https://whl.natten.org"]
# ///

# %%
# Set Up
# ------
# StormCast-CONUS requires a low-resolution global conditioning source. The model's
# ``default_sources`` recommend [`earth2studio.data.GFS_FX`][earth2studio.data.GFS_FX]
# forecasts bilinearly regridded onto the HRRR grid, and the runner fetches them for
# every forecast step. A global analysis or forecast source such as
# [`earth2studio.data.ARCO_ERA5`][earth2studio.data.ARCO_ERA5] can be used instead by
# regridding it to the model grid with a
# [`earth2studio.data.RegriddedSource`][earth2studio.data.RegriddedSource] and passing it
# as the ``forcing`` argument. To emulate operational latency, for example a 06 UTC
# run conditioned on the 00 UTC GFS cycle because the 06 UTC cycle is not yet
# published, wrap the conditioning source in
# [`earth2studio.data.InitOffsetSource`][earth2studio.data.InitOffsetSource]
# with ``offset=np.timedelta64(-6, "h")``.
#
# %%
import os

import numpy as np
from loguru import logger
from tqdm import tqdm

logger.remove()
logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)

os.makedirs("outputs", exist_ok=True)
from dotenv import load_dotenv

load_dotenv()

from earth2studio.data import HRRR
from earth2studio.io import ZarrBackend
from earth2studio.models.px import StormCastCONUS

# Load the model from the default package
package = StormCastCONUS.load_default_package()

# Conditioning is not part of the model: the runner fetches it from the model's
# default sources (regridded GFS_FX), so nothing needs to be specified here
model = StormCastCONUS.load_model(package)

# Create the HRRR initial-condition data source
data = HRRR()

# Create the IO handler, store in memory
io = ZarrBackend()

# %%
# Execute the Workflow
# --------------------
# With all components initialized, a ``Pipeline`` runs the workflow. It fetches the
# initial condition from ``data`` and the conditioning from the model's default
# sources, rolls the model forward and writes each step into the IO backend.
# We save only ``t2m`` and ``refc`` to keep memory usage manageable; the full model
# state has 99 channels on the 1024 × 1792 CONUS grid.
#
# For the forecast we will predict 4 hours ahead.

# %%
import torch

from earth2studio.run import Pipeline, work_items

nsteps = 4
date = "2022-11-04T18:00:00"

items = work_items(
    [np.datetime64(date)],
    final_lead_time=np.timedelta64(nsteps, "h"),
)
Pipeline.from_model(
    model,
    data,
    output={"forecast": io},
    output_variables={"forecast": ["t2m", "refc"]},
    device="cuda" if torch.cuda.is_available() else "cpu",
).run(items)

print(io.root.tree())

# %%
# Post Processing
# ---------------
# The last step is to post-process and visualise the results. We use Cartopy with the
# HRRR Lambert Conformal projection to plot the CONUS domain. Both composite
# reflectivity and 2-m temperature are shown at the final lead time.
#
# Notice that the Zarr IO function has additional APIs to interact with the stored data.

# %%
import cartopy
import cartopy.crs as ccrs
import matplotlib.pyplot as plt

forecast = f"{date}"
step = nsteps  # lead time in hours (1 h time step)

# HRRR Lambert Conformal projection
projection = ccrs.LambertConformal(
    central_longitude=262.5,
    central_latitude=38.5,
    standard_parallels=(38.5, 38.5),
    globe=ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229),
)


def plot_field(ax, data, title, cmap, vmin=None, vmax=None):
    """Plot a 2-D field on the HRRR Lambert Conformal grid."""
    im = ax.pcolormesh(
        model.lon,
        model.lat,
        data,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(im, ax=ax, shrink=0.6, pad=0.04)
    ax.set_title(title)
    ax.coastlines()
    ax.gridlines()
    ax.add_feature(
        cartopy.feature.STATES.with_scale("50m"),
        linewidth=0.5,
        edgecolor="black",
        zorder=2,
    )


plt.close("all")
fig, (ax1, ax2) = plt.subplots(
    nrows=1, ncols=2, subplot_kw={"projection": projection}, figsize=(20, 6)
)

# Composite reflectivity — mask sub-zero values which are not physically meaningful
refc = io["refc"][0, step]
plot_field(
    ax1,
    np.where(refc > 0, refc, np.nan),
    f"{forecast} - Reflectivity (dBZ) - Lead time: {step}h",
    cmap="gist_ncar",
    vmin=0,
    vmax=60,
)

# 2-m temperature
plot_field(
    ax2,
    io["t2m"][0, step],
    f"{forecast} - 2m Temperature (K) - Lead time: {step}h",
    cmap="Spectral_r",
)

plt.tight_layout()
plt.savefig(f"outputs/04_{date}_refc_t2m.jpg", dpi=150, bbox_inches="tight")
