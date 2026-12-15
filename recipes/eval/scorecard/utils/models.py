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

"""Model adapters the scorecard campaigns reference from yaml.

:class:`WeatherNext2Members` builds one WeatherNext 2 ensemble out of the four
operational checkpoints, each supplying a contiguous block of members::

    model:
      architecture: scorecard.utils.models.WeatherNext2Members
      load_args:
        ensemble_size: ${ensemble_size}
        members_per_rank: ${scoring.online.members_per_rank}
        members_per_checkpoint: 16
        scoring_mode: ${scoring.mode}
"""

from __future__ import annotations

import os

from loguru import logger

from earth2studio.models.auto import Package
from earth2studio.models.px import WeatherNext2

#: Operational WeatherNext 2 checkpoints (``checkpoint_member`` 1 through 4).
WN2_CHECKPOINTS = 4


def checkpoint_for_rank(
    rank: int,
    ensemble_size: int,
    members_per_rank: int,
    members_per_checkpoint: int,
) -> int:
    """WeatherNext 2 checkpoint of the members a rank carries.

    Online scoring lays ranks out in blocks of ``G = ensemble_size /
    members_per_rank``; rank ``b * G + g`` carries members ``[g * K, (g + 1) *
    K)`` with ``K = members_per_rank``. Member ``m`` comes from checkpoint
    ``m // members_per_checkpoint + 1``.

    Parameters
    ----------
    rank : int
        Global rank.
    ensemble_size : int
        Members of one ensemble.
    members_per_rank : int
        Members each rank carries.
    members_per_checkpoint : int
        Members each checkpoint supplies.

    Returns
    -------
    int
        Checkpoint member, from 1 through 4.

    Raises
    ------
    ValueError
        If the layout does not split into whole checkpoint blocks, or a rank
        carries members of two checkpoints.
    """
    if members_per_rank < 1 or ensemble_size % members_per_rank:
        raise ValueError(
            f"members_per_rank={members_per_rank} must divide "
            f"ensemble_size={ensemble_size}"
        )
    if ensemble_size != WN2_CHECKPOINTS * members_per_checkpoint:
        raise ValueError(
            f"ensemble_size={ensemble_size} must be {WN2_CHECKPOINTS} checkpoints "
            f"x members_per_checkpoint={members_per_checkpoint}"
        )
    group = ensemble_size // members_per_rank
    first = (rank % group) * members_per_rank
    last = first + members_per_rank - 1
    checkpoint = first // members_per_checkpoint + 1
    if last // members_per_checkpoint + 1 != checkpoint:
        raise ValueError(
            f"rank {rank} carries members {first}-{last}, which span two "
            f"checkpoints; members_per_rank must divide members_per_checkpoint"
        )
    return checkpoint


class WeatherNext2Members(WeatherNext2):
    """WeatherNext 2 loading the checkpoint of the members its rank carries.

    The four checkpoints form one ensemble: checkpoint ``c`` supplies members
    ``[(c - 1) * members_per_checkpoint, c * members_per_checkpoint)``, each
    member drawing its own noise from the run's per-member seed. Every rank
    reads its global rank from ``RANK``, which ``torch.distributed.run``
    sets, and loads the one checkpoint its members come from; the model it
    returns is a plain :class:`earth2studio.models.px.WeatherNext2`.

    Parameters
    ----------
    ckpt : fgn.CheckPoint
        Model checkpoint containing weights.
    land_sea_mask : np.ndarray
        Land-sea mask on the WeatherNext grid.
    geopotential_at_surface : np.ndarray
        Surface geopotential on the WeatherNext grid.
    jit_compile : bool, optional
        JIT-compile the model forward pass, by default True.
    track_cyclones : bool, optional
        Accumulate tropical cyclone tracks, by default False.
    """

    @classmethod
    def load_model(  # type: ignore[override]
        cls,
        package: Package,
        ensemble_size: int = 64,
        members_per_rank: int = 1,
        members_per_checkpoint: int = 16,
        scoring_mode: str = "online",
        jit_compile: bool = True,
    ) -> WeatherNext2:
        """Load the checkpoint of this rank's members.

        Parameters
        ----------
        package : Package
            WeatherNext 2 package holding all four checkpoints.
        ensemble_size : int, optional
            Members of one ensemble, by default 64.
        members_per_rank : int, optional
            Members each rank carries, by default 1.
        members_per_checkpoint : int, optional
            Members each checkpoint supplies, by default 16.
        scoring_mode : str, optional
            The campaign's ``scoring.mode``, by default "online". Only online
            scoring lays members out in the rank blocks this mapping assumes.
        jit_compile : bool, optional
            JIT-compile the model forward pass, by default True.

        Returns
        -------
        WeatherNext2
            The model with this rank's checkpoint.

        Raises
        ------
        ValueError
            If scoring is not online, or a rank would carry members of two
            checkpoints.
        """
        if scoring_mode != "online":
            raise ValueError(
                f"WeatherNext2Members needs online scoring, not scoring.mode="
                f"{scoring_mode!r}: other modes do not give each rank the "
                "members of one checkpoint"
            )
        rank = int(os.environ.get("RANK", "0"))
        checkpoint = checkpoint_for_rank(
            rank, ensemble_size, members_per_rank, members_per_checkpoint
        )
        if rank == 0:
            # The recipe loads on rank 0 before the other ranks, so they find
            # the package in its cache. Fetch all four checkpoints here.
            # Otherwise the ranks of checkpoints 2 to 4 would all download the
            # same files into that cache at once.
            for member in range(1, WN2_CHECKPOINTS + 1):
                package.resolve(cls._params_path(member))
        logger.info(f"rank {rank}: WeatherNext 2 checkpoint member {checkpoint}")
        return WeatherNext2.load_model(
            package, jit_compile=jit_compile, checkpoint_member=checkpoint
        )
