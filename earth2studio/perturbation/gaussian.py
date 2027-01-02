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

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import xarray as xr
from typing_extensions import Self

from earth2studio.models.utils import fork_rng
from earth2studio.utils import handshake_dim
from earth2studio.utils.checkpoint import bind_checkpoint_state
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)

try:
    from torch_harmonics import InverseRealSHT
except ImportError:
    OptionalDependencyFailure("perturbation")
    InverseRealSHT = None


@dataclass
class _GaussianCheckpointState:
    generator_state: torch.Tensor | None = None


class Gaussian:
    """Standard Gaussian peturbation

    Parameters
    ----------
    noise_amplitude : float | Tensor, optional
        Noise amplitude, by default 0.05. If a tensor,
        this must be broadcastable with the input data.
    seed : int | None, optional
        Seed for the internal generator, by default None.
    """

    def __init__(
        self, noise_amplitude: float | torch.Tensor = 0.05, seed: int | None = None
    ):
        self.noise_amplitude = (
            noise_amplitude
            if isinstance(noise_amplitude, torch.Tensor)
            else torch.Tensor([noise_amplitude])
        )
        self.generator: torch.Generator | None = None
        self.seed = seed
        self._reseeded = False
        self.checkpoint = bind_checkpoint_state(_GaussianCheckpointState())

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Initialize or reset the perturbation's isolated random stream.

        Parameters
        ----------
        seed : int
            Seed for the noise draws
        reset : bool, optional
            Reset an existing stream, by default True. If False, an already
            seeded stream is kept.
        """
        if reset or (self.seed is None and self.generator is None):
            self.seed = seed
            self.generator = None
            # A reseed restarts the stream, even over a loaded checkpoint state.
            self._reseeded = True

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Apply perturbation method

        Parameters
        ----------
        x : xr.DataArray
            xarray DataArray intended to apply perturbation on

        Returns
        -------
        xr.DataArray
            Perturbed DataArray with the coordinates of the input
        """
        # Torch generator is used for seeding and checkpointing the noise stream
        tensor, _ = x.e2s.to_torch()
        generator = self._get_generator(tensor.device)
        pre_state = generator.get_state()
        noise_amplitude = self.noise_amplitude.to(tensor.device)
        y = tensor + noise_amplitude * torch.randn(
            tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator
        )
        self._save_generator_state(pre_state, generator.get_state(), generator)
        return from_torch(y, x)

    def _get_generator(self, device: torch.device) -> torch.Generator:
        if self.generator is None or self.generator.device != device:
            self.generator = torch.Generator(device=device)
            if (
                not self._reseeded
                and self.checkpoint.checkpoint_state_loaded
                and self.checkpoint.generator_state is not None
            ):
                self.generator.set_state(self.checkpoint.generator_state.cpu())
            elif self.seed is not None:
                self.generator.manual_seed(self.seed)
            else:
                self.generator.seed()
        return self.generator

    def _save_generator_state(
        self,
        pre_state: torch.Tensor,
        post_state: torch.Tensor,
        generator: torch.Generator,
    ) -> None:
        if not self.checkpoint.checkpoint_enabled:
            return

        level = self.checkpoint.checkpoint_level
        if level < 1:
            self.checkpoint.generator_state = None
            return

        generator_state = pre_state if level == 1 else post_state
        self.checkpoint.generator_state = generator_state.to(
            self.checkpoint.device
        ).clone()


@check_optional_dependencies()
class CorrelatedSphericalGaussian:
    """Produces Gaussian random field on the sphere with Matern covariance peturbation
    method output to a lat lon grid.

    Warning
    -------
    Presently this method generates noise on equirectangular grid of size [N, 2*N] when
    N is even or [N+1, 2*N] when N is odd.

    Parameters
    ----------
    noise_amplitude : float | torch.Tensor
        Overall amplitude scaling factor for the noise field. Must be provided.
    sigma : float, optional
        Standard deviation of the noise field, by default 1.0
    length_scale : float, optional
        Spatial correlation length scale in meters, by default 5.0e5
    time_scale : float, optional
        Temporal correlation scale in hours for the AR(1) process, by default 48.0

    Note
    ----
    Draws from the global Torch RNG until :meth:`set_rng` seeds it, after which
    draws come from an isolated stream that leaves global RNG state untouched.

    Raises
    ------
    ValueError
        If noise_amplitude is not provided
    """

    def __init__(
        self,
        noise_amplitude: float | torch.Tensor,
        sigma: float = 1.0,
        length_scale: float = 5.0e5,
        time_scale: float = 48.0,
    ) -> None:
        if noise_amplitude is None:
            raise ValueError("pass noise amplitude")
        self.sigma = sigma
        self.length_scale = length_scale
        self.time_scale = time_scale
        self.noise_amplitude = (
            noise_amplitude
            if isinstance(noise_amplitude, torch.Tensor)
            else torch.Tensor([noise_amplitude])
        )
        self._seed: int | None = None
        self._rng_states: dict[str, torch.Tensor] = {}

    def set_rng(self, seed: int, reset: bool = True) -> None:
        """Initialize or reset the perturbation's isolated random stream.

        Parameters
        ----------
        seed : int
            Seed for the noise draws
        reset : bool, optional
            Reset an existing stream, by default True. If False, an already
            seeded stream is kept.
        """
        if reset or self._seed is None:
            self._seed = seed
            self._rng_states = {}

    @torch.inference_mode()
    def __call__(self, x: xr.DataArray) -> xr.DataArray:
        """Apply perturbation method

        Parameters
        ----------
        x : xr.DataArray
            xarray DataArray intended to apply perturbation on, must contain "lat" and
            "lon" dimensions in the last two dims

        Returns
        -------
        xr.DataArray
            Perturbed DataArray with the coordinates of the input
        """
        # Check the required dimensions are present
        handshake_dim(x, required_dim="lat", required_index=-2)
        handshake_dim(x, required_dim="lon", required_index=-1)

        # Spherical harmonic transform requires torch
        tensor, _ = x.e2s.to_torch()
        shape = tensor.shape

        # Check the ratio
        if 2 * (shape[-2] // 2) != shape[-1] / 2:
            raise ValueError("Lat/lon aspect ration must be N:2N or N+1:2N")

        nlat = 2 * (shape[-2] // 2)  # Noise only support even lat count
        # The sampler draws its initial coefficients on construction
        with fork_rng(self._seed, tensor.device, self._rng_states):
            sampler = CorrelatedSphericalField(
                nlat=nlat,
                length_scale=self.length_scale,
                time_scale=self.time_scale,
                sigma=self.sigma,
                N=np.prod(shape[:-2], dtype=int),
            )
            sampler = sampler.to(tensor.device)
            # Transform one member at a time to keep peak memory down
            coeffs = sampler.coeff[0].chunk(shape[0])
            sample_noise = torch.cat([sampler.isht(c) for c in coeffs]) * 4 * np.pi
        sample_noise = sample_noise.reshape(*shape[:-2], nlat, 2 * nlat)

        # Hack for odd lat coords
        if shape[-2] % 2 == 1:
            noise = torch.zeros_like(tensor)
            noise[..., :-1, :] = sample_noise
            noise[..., -1:, :] = noise[..., -2:-1, :]
        else:
            noise = sample_noise

        noise_amplitude = self.noise_amplitude.to(tensor.device)
        return from_torch(tensor + noise_amplitude * noise, x)


class CorrelatedSphericalField(torch.nn.Module):
    """
    This class was taken from https://github.com/ankurmahesh/earth2mip-fork/blob/HENS/earth2mip/ensemble_utils.py#L392-L531.
    Reference publication: A.Mahesh et al. Huge Ensembles Part I: Design of Ensemble Weather Forecasts using Spherical Fourier Neural Operators https://arxiv.org/abs/2408.03100.

    This class can be used to create noise on the sphere
    with a given length scale (in m) and time scale (in hours).

    It mimics the implementation of the SPPT: Stochastic Perturbed
    Parameterized Tendency in this paper:

    https://www.ecmwf.int/sites/default/files/elibrary/2009/11577-stochastic-parametrization-and-model-uncertainty.pdf

    Parameters
    ----------
    nlat : int
        Number of latitudinal modes;
        longitudinal modes are 2*nlat.
    length_scale : float
        Correlation length scale in meters that determines the spatial decorrelation
        distance of the noise field on the sphere
    time_scale : int
        Time scale in hours for the AR(1) process, that governs
        the evolution of the coefficients
    sigma: float
        desired standard deviation of the field in grid point space
    N: int
        Number of latent dimensions
    grid : string, default is "equiangular"
        Grid type. Currently supports "equiangular" and
        "legendre-gauss".
    dtype : torch.dtype, default is torch.float32
        Numerical type for the calculations.
    """

    def __init__(
        self,
        nlat: int,
        length_scale: float,
        time_scale: float,
        sigma: float,
        N: int,
        grid: str = "equiangular",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.sigma = sigma
        dt = 6.0
        self.phi = np.exp(-dt / time_scale)

        # Number of latitudinal modes.
        self.nlat = nlat

        # Inverse SHT
        self.isht = InverseRealSHT(
            self.nlat, 2 * self.nlat, grid=grid, norm="backward"
        ).to(dtype=dtype)
        self.lmax = self.isht.lmax
        self.mmax = self.isht.mmax

        r_earth = 6.371e6
        # kT is defined on slide 7
        self.kT = (length_scale / r_earth) ** 2 / 2
        F0 = self.calculateF0(self.sigma, self.phi, self.lmax, self.kT)

        prods = (
            torch.tensor([j * (j + 1) for j in range(0, self.lmax)])
            .view(self.lmax, 1)
            .repeat(1, self.mmax)
        )

        sigma_n = torch.tril(torch.exp(-self.kT * prods / 2) * F0)
        self.register_buffer("sigma_n", sigma_n)

        # Save mean and var of the standard Gaussian.
        # Need these to re-initialize distribution on a new device.
        mean = torch.tensor([0.0]).to(dtype=dtype)
        var = torch.tensor([1.0]).to(dtype=dtype)
        self.register_buffer("mean", mean)
        self.register_buffer("var", var)
        self.N = N

        # Standard normal noise sampler.
        # Why is this defined in the init? Not sure, would be a lot more flexible
        # in the call function
        self.gaussian_noise = torch.distributions.normal.Normal(self.mean, self.var)
        xi = self.gaussian_noise.sample(
            torch.Size((self.N, self.lmax, self.mmax, 2))
        ).squeeze()
        xi = torch.view_as_complex(xi)

        # Set specrtral cofficients to this value at initial time
        # for stability in teh AR(1) process.  See link in description
        coeff: torch.tensor = ((1 - self.phi**2) ** (-0.5)) * self.sigma_n * xi
        coeff = coeff.unsqueeze(0)
        self.register_buffer("coeff", coeff)

    def calculateF0(
        self, sigma: float, phi: float, lmax: int, kT: float
    ) -> torch.Tensor:
        """This function scales the coefficients such that their grid-point standarddeviation is sigma.
        sigma is the desired variance phi is a np.exp(-dt/time_scale)
        """
        numerator = sigma**2 * (1 - (phi**2))
        wavenumbers = torch.arange(1, lmax)
        denominator = (2 * wavenumbers + 1) * torch.exp(
            -kT * wavenumbers * (wavenumbers + 1)
        )
        denominator = 2 * torch.Tensor(denominator).sum()

        return (numerator / denominator) ** 0.5

    def forward(self, x: torch.Tensor, time: np.datetime64 = None) -> torch.Tensor:
        """Generate and return a field with a correlated length scale.

        Update the coefficients using an AR(1) process.
        """
        noises = []
        # iterate over samples in batch
        for _ in range(x.shape[0]):
            noise = self.isht(self.coeff) * 4 * np.pi  # type: ignore
            noises.append(noise.reshape(1, 1, 1, self.N, self.nlat, self.nlat * 2))

            # Sample Gaussian noise. # TODO why??? for next step maybe?
            xi = self.gaussian_noise.sample(
                torch.Size((self.N, self.lmax, self.mmax, 2))
            ).squeeze()
            xi = torch.view_as_complex(xi)

            self.coeff = (self.phi * self.coeff) + (self.sigma_n * xi)  # type: ignore

        return torch.cat(noises)

    def to(self, *args: Any, **kwargs: Any) -> Self:
        """Override cuda and to methods so sampler gets initialized with mean and
        variance on the correct device, to(*args, **kwargs)
        """
        super().to(*args, **kwargs)
        self.gaussian_noise = torch.distributions.normal.Normal(self.mean, self.var)

        return self
