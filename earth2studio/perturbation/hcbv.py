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

from __future__ import annotations

from collections.abc import Generator
from typing import cast

import numpy as np
import torch
import xarray as xr
from loguru import logger

from earth2studio.data import DataSource, fetch_data
from earth2studio.models.px import PrognosticModel
from earth2studio.models.utils import fork_rng
from earth2studio.perturbation.base import Perturbation
from earth2studio.utils import handshake_dim, handshake_size
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.time import to_time_array
from earth2studio.utils.type import TimeArray


class HemisphericCentredBredVector:
    """Bred Vector perturbation method, following the approach introduced in
    'Huge Ensembles Part I: Design of Ensemble Weather Forecasts using Spherical Fourier
    Neural Operators'. The vector is bred by advancing in time. The bred vector is
    scaled seperately in the northern and southern extra-tropics and interpolated in the
    tropics. Additionally, it applies a centred perturbation, ie generating two
    perturbed stated by adding and subtracting the bred vector, respecitvely.


    Parameters
    ----------
    model : PrognosticModel
        Dynamical model, typically this is the prognostic AI model
    data : DataSource
        data source for obtaining warmup time steps
    seeding_perturbation_method : Perturbation, optional
        Method to seed the Bred Vector perturbation that will be applied to the initial
        input of the model.
    noise_amplitude : float | Tensor, optional
        Noise amplitude, by default 0.05. If a tensor, this must be broadcastable with
        the input data
    integration_steps : int, optional
        Number of integration steps to use in forward call, by default 3

    Note
    ----
    For additional information:

    - https://arxiv.org/abs/2408.03100
    - https://journals.ametsoc.org/view/journals/bams/74/12/1520-0477_1993_074_2317_efantg_2_0_co_2.xml
    - https://en.wikipedia.org/wiki/Bred_vector
    """

    def __init__(
        self,
        model: PrognosticModel,
        data: DataSource,
        seeding_perturbation_method: Perturbation,
        noise_amplitude: float | torch.Tensor = 0.35,
        integration_steps: int = 3,
    ) -> None:
        self.model = model
        self.data = data
        self.noise_amplitude = (
            noise_amplitude
            if isinstance(noise_amplitude, torch.Tensor)
            else torch.Tensor(
                [noise_amplitude]
                * cast(xr.DataArray, self.model.input_coords()).sizes["variable"]
            )[:, None, None]
        )
        self.integration_steps = integration_steps
        self.seeding_perturbation_method = seeding_perturbation_method
        self.set_clip_indices()
        self._residual: list[torch.Tensor] = []
        self._residual_time: TimeArray | None = None
        self._seed: int | None = None
        self._rng_states: dict[str, torch.Tensor] = {}

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Seed the noise stream, clearing carried paired members on reset.

        With reset=False, an existing stream and its paired member are retained.
        A paired member is only used for the time it was generated for.
        The caller owns seeding the dynamical model, which may be shared with a
        forecast runner. Seeded noise draws leave global Torch RNG unchanged.
        """
        if reset or self._seed is None:
            self._seed = seed
            self._rng_states = {}
            self._residual = []
        set_rng = getattr(self.seeding_perturbation_method, "set_rng", None)
        if callable(set_rng):
            set_rng(seed, reset=reset)

    @torch.inference_mode()
    def create_generator(
        self, time: TimeArray, generator_size: int = 1, device: torch.device = "cpu"
    ) -> Generator[torch.Tensor]:
        """Creates and initializes the perturbation generator"""
        from earth2studio.run import map_field

        # Initialize your IC or other necessary components
        batch_size = generator_size // 2
        input_coords = cast(xr.DataArray, self.model.input_coords())

        time = to_time_array(time)
        warmup_times = (
            time
            + np.arange(-self.integration_steps, 1)
            * cast(xr.DataArray, self.model.output_coords(input_coords))
            .coords["lead_time"]
            .values
        )
        input_data = fetch_data(
            source=self.data,
            time=warmup_times,
            variable=input_coords.coords["variable"].values,
            lead_time=input_coords.coords["lead_time"].values,
            device=device,
        )
        input_data = map_field(input_data, input_coords).astype(input_coords.dtype)

        if input_coords.sizes["lead_time"] > 1:
            logger.warning(
                "Input data / models that require multiple lead times may lead to unexpected behavior"
            )

        # get unperturbed intital state, assuming tensor always has 6 dims
        state = (
            input_data.isel(time=slice(0, 1))
            .expand_dims(batch=np.arange(batch_size))
            .copy(deep=True)
        )
        xunp, _ = state.e2s.to_torch()
        # Commenting here, not tested for when multiple lead times are needed
        # May work...

        # generate perturbed initial state
        with fork_rng(self._seed, xunp.device, self._rng_states):
            xper, _ = self.seeding_perturbation_method(
                state.copy(deep=True)
            ).e2s.to_torch()

        for ii in range(self.integration_steps):
            xunp = cast(
                xr.DataArray, self.model(from_torch(xunp, state))
            ).e2s.to_torch()[0]
            xper = cast(
                xr.DataArray, self.model(from_torch(xper, state))
            ).e2s.to_torch()[0]
            dx = xper - xunp

            hem_norm = self.hemispheric_norm(dx, device)
            # Replace zero elements with 1 in hemispheric norm, we do this because when
            # hem norm is zero we know dx is 0, so this just makes the next line computable
            hem_norm[hem_norm == 0] = 1

            dx = self.noise_amplitude * (dx / hem_norm)
            state = (
                input_data.isel(time=slice(ii + 1, ii + 2))
                .expand_dims(batch=np.arange(batch_size))
                .copy(deep=True)
            )
            xunp, _ = state.e2s.to_torch()
            xper = xunp + dx
            # self.force_non_neg(xper[i : i + 1])

        # Yield single batches in alternating order to keep perturbation centered
        for i in range(batch_size):
            yield self.force_non_neg(xper[i : i + 1])
            yield self.force_non_neg(xunp[i : i + 1] - dx[i : i + 1])

    def set_clip_indices(self) -> None:
        """If humidity and tcwv in variable set, add to list of variables to clip"""
        self.clip_idcs = []
        for ii, var in enumerate(
            cast(xr.DataArray, self.model.input_coords()).coords["variable"].values
        ):
            var = str(var).split(":", 1)[0]
            if var[0] == "q" or var == "tcwv" or var[0] == "r" or var[:2] == "tp":
                self.clip_idcs.append(ii)
        return

    def hemispheric_norm(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Calculate norm of fields speperately in northern and southern extra-tropics

        Parameters
        ----------
        x : torch.Tensor
            Input tensor to apply norm to
        """
        nvar, nlat, nlon = x.shape[-3:]
        ex_tropic = int(
            70 / 180 * nlat
        )  # using 70deg for extra-tropics like in hens publication
        in_tropic = nlat - 2 * ex_tropic

        jac = torch.sin(torch.linspace(0, torch.pi, nlat))[:, None].to(device)
        weights = (torch.pi / nlat) * (2 * torch.pi / nlon) * jac
        weights = weights / weights.mean()

        # compute norms on northern and southern hemisphere
        north = torch.sqrt(
            torch.mean(
                x[..., :ex_tropic, :] ** 2 * weights[:ex_tropic,],
                dim=(-2, -1),
            )
        )
        south = torch.sqrt(
            torch.mean(x[..., -ex_tropic:, :] ** 2 * weights[-ex_tropic:], dim=(-2, -1))
        )

        # interpolate in tropics
        tropic = torch.zeros(north.shape[0], 1, 1, nvar, in_tropic).to(device)
        for batch in range(north.shape[0]):
            for var in range(nvar):
                tropic[batch, 0, 0, var] = torch.linspace(
                    north[batch, 0, 0, var], south[batch, 0, 0, var], in_tropic
                )

        # expand and concatenate
        north = north[..., None].repeat(1, 1, 1, 1, ex_tropic)
        south = south[..., None].repeat(1, 1, 1, 1, ex_tropic)

        return torch.cat([north, tropic, south], dim=-1)[..., None]

    def force_non_neg(self, x: torch.Tensor) -> torch.Tensor:
        """Clip variables to non-negative values

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        """
        nn = x[:, :, :, self.clip_idcs, ...]
        nn = torch.where(nn < 0.0, 0.0, nn)
        x[:, :, :, self.clip_idcs, ...] = nn
        return x

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Apply perturbation method

        Parameters
        ----------
        x : xr.DataArray
            xarray DataArray intended to apply perturbation on, the array values are
            not used in this perturbation method. Must contain dimensions (Any, "time",
            "lead_time", "variable", "lat", "lon"). Time and lead_time must have size 1.

        Returns
        -------
        xr.DataArray
            DataArray of bred vector perturbed states with the coordinates of the input
        """
        # Check the required dimensions are present
        # We should probably run the perturbation and then check the output noise can
        # match the size of the input tensor
        handshake_dim(x, required_dim="time", required_index=-5)
        handshake_dim(x, required_dim="lead_time", required_index=-4)
        handshake_dim(x, required_dim="variable", required_index=-3)
        handshake_dim(x, required_dim="lat", required_index=-2)
        handshake_dim(x, required_dim="lon", required_index=-1)
        handshake_size(x, required_dim="time", required_size=1)

        if x.ndim != 5 and x.ndim != 6:
            raise ValueError("Input DataArray needs 5 or 6 dimensions")

        device = x.e2s.to_torch()[0].device
        self.noise_amplitude = self.noise_amplitude.to(device)

        # Not the cleanest but works
        if x.ndim == 5:
            batch_size = 1
        if x.ndim == 6:
            batch_size = x.shape[0]

        # This is some pretty annoying logic to deal with storing the centered
        # perturbation for odd batch sizes... could be worse probably can be better
        # TLDR: if odd batch, store the last generated perturbation for next call
        # The stored member is a full state, so drop it when the time changes
        time = x.coords["time"].values
        if self._residual_time is None or time[0] != self._residual_time[0]:
            self._residual = []
            self._residual_time = time
        generator_size = 2 * int((batch_size + 1 - len(self._residual)) // 2)
        # Special case where we can skip the generation
        if generator_size == 0:
            noise = [self._residual.pop()]
        else:
            # Create generator if it doesn't exist
            generator = self.create_generator(
                time, generator_size=generator_size, device=device
            )
            # Generate noise, and concat in batch dimension
            noise = self._residual + [next(generator) for _ in range(generator_size)]
            # If we have an extra output (odd batch size) store it for next call
            try:
                self._residual = [noise.pop(batch_size)]
            except IndexError:
                self._residual = []

        # Sanity checkout for this perturbation
        if len(noise) != batch_size:
            raise ValueError(
                "Seems something went wrong in the perturbation, open an issue with your setup"
            )

        out = torch.cat(noise, dim=0)
        if x.ndim == 5:
            out = out.squeeze(0)

        return from_torch(out, x)
