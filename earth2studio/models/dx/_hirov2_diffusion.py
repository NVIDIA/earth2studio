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

"""Bridge the released HiROv2 experts to the PhysicsNeMo EDM sampler."""

from collections.abc import Callable
from math import sqrt
from typing import cast

import torch
from fme.downscaling.data.static import StaticInputs
from fme.downscaling.predictors.serial_denoising import DenoisingMoEPredictor
from physicsnemo.diffusion.noise_schedulers import EDMNoiseScheduler
from physicsnemo.diffusion.samplers import (
    EDMStochasticEulerSolver,
    EDMStochasticHeunSolver,
    sample,
)


def sample_edm(
    predict_x0: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    latents: torch.Tensor,
    sigma_min: float,
    sigma_max: float,
    num_steps: int,
    churn: float,
) -> torch.Tensor:
    """Sample with HiRO's Karras schedule, precision, churn and final Euler step."""
    if num_steps < 2 or not 0 <= churn <= num_steps * (sqrt(2) - 1):
        raise ValueError(
            "HiROv2 requires at least two EDM steps and churn within the "
            "PhysicsNeMo solver's unclipped range"
        )
    scheduler = EDMNoiseScheduler(sigma_min=sigma_min, sigma_max=sigma_max, rho=7.0)
    dtype = torch.float32 if latents.device.type == "mps" else torch.float64
    steps = scheduler.timesteps(num_steps, device=latents.device, dtype=dtype)

    def rhs(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # The entire batch shares a sigma; fme's expert router takes a scalar.
        sigma = t[0]
        return (x - predict_x0(x, sigma).to(dtype)) / sigma

    # Use the stochastic solvers even at zero churn: fme still consumes a
    # same-shaped random draw at each step, affecting subsequent tile draws.
    heun = EDMStochasticHeunSolver(rhs, num_steps=num_steps, S_churn=churn)
    euler = EDMStochasticEulerSolver(rhs, num_steps=num_steps, S_churn=churn)

    class Solver:
        def step(
            self, x: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor
        ) -> torch.Tensor:
            solver = euler if t_next[0] == 0 else heun
            return solver.step(x, t, t_next)

    result = sample(
        rhs,
        latents.to(dtype) * steps[0],
        scheduler,
        num_steps=num_steps,
        solver=Solver(),
        time_steps=steps,
    )
    return cast(torch.Tensor, result).to(latents.dtype)


def generate_fields(
    predictor: DenoisingMoEPredictor,
    coarse_data: dict[str, torch.Tensor],
    static_inputs: StaticInputs | None,
    n_samples: int,
) -> dict[str, torch.Tensor]:
    """Run PhysicsNeMo sampling with the pinned fme checkpoint and conditioning."""
    # Keep fme's expert weights, sigma dispatch, normalization and residual
    # reconstruction. Only the EDM numerical integration changes.
    inputs, latents = predictor._primary.prepare_generation_inputs(
        coarse_data, static_inputs, n_samples
    )

    def predict_x0(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return predictor._dispatch_module(x, inputs, sigma)

    normalized = sample_edm(
        predict_x0,
        latents,
        predictor._sigma_schedule_min,
        predictor._sigma_schedule_max,
        predictor._num_diffusion_generation_steps,
        predictor._churn,
    )
    fields, _ = predictor._primary.postprocess_generated(
        normalized, coarse_data, n_samples
    )
    return fields
