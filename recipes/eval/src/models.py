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

"""Model loading from Hydra config nodes.

A model node names an ``architecture`` (an ``AutoModelMixin`` class) and may
add ``package_path``, ``load_args`` and ``load_args_by_member``; Hydra
instantiates ``_target_`` nodes directly.  Every load runs on rank 0 first,
which fills a shared package cache once before the other ranks read it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import hydra
from loguru import logger
from omegaconf import DictConfig, open_dict

from earth2studio.models.dx import DiagnosticModel
from earth2studio.models.px import PrognosticModel

from .logs import rank0_first_checked


def load_from_node(node: DictConfig | dict, kind: str = "model") -> Any:
    """Load a model described by a config node.

    Parameters
    ----------
    node : DictConfig | dict
        Either a Hydra ``_target_`` block, or a node with ``architecture``
        (fully qualified class name), optional ``package_path`` and optional
        ``load_args`` forwarded to ``load_model``.  A ``load_args_by_member``
        must be resolved first (see :func:`resolve_member_load_args`).
    kind : str, optional
        Label for log messages, by default "model"

    Returns
    -------
    Any
        The loaded model, not yet placed on a device.
    """
    if "_target_" in node:
        model = rank0_first_checked(lambda: hydra.utils.instantiate(node))
        logger.success(f"Instantiated {kind}: {type(model).__name__}")
        return model
    if "architecture" not in node:
        raise ValueError(
            f"A {kind} node needs '_target_' or 'architecture'; got keys "
            f"{list(node.keys())}"
        )
    if node.get("load_args_by_member"):
        raise ValueError(
            f"The {kind} node sets load_args_by_member, which only the "
            "prognostic model of an online-scored campaign supports"
        )
    cls = hydra.utils.get_class(node["architecture"])
    load_args: dict[str, Any] = dict(node.get("load_args", {}) or {})

    def load() -> Any:
        # Packages are lazy: the download happens inside load_model, so the
        # whole load runs rank 0 first.
        if node.get("package_path"):
            from earth2studio.models.auto import Package

            package = Package(node["package_path"])
        else:
            package = cls.load_default_package()
        return cls.load_model(package=package, **load_args)

    # With load_args_by_member, rank 0 then one rank per other checkpoint
    # load ahead of the rest, so each file is downloaded once.
    model = rank0_first_checked(load, node.get("load_first"))
    logger.success(f"Loaded {kind}: {cls.__name__}")
    return model


def _member_nodes(node: Any) -> Iterator[DictConfig]:
    """Every config node under ``node`` that sets ``load_args_by_member``."""
    if not isinstance(node, DictConfig):
        return
    if node.get("load_args_by_member"):
        yield node
    for value in node.values():
        yield from _member_nodes(value)


def has_member_load_args(cfg: DictConfig) -> bool:
    """Whether any node under ``cfg.model`` sets ``load_args_by_member``."""
    return next(_member_nodes(cfg.get("model")), None) is not None


def resolve_member_load_args(
    cfg: DictConfig, member_ids: Sequence[int], ensemble_size: int, lead: bool
) -> None:
    """Fold ``load_args_by_member`` into ``load_args`` for this rank's members.

    ``load_args_by_member`` lists one value of a ``load_model`` argument per
    checkpoint.  The members are shared out evenly in order: with
    ``{checkpoint_member: [1, 2, 3, 4]}`` and 16 members, members 0-3 get
    checkpoint 1, members 4-7 checkpoint 2, and so on.  A rank loads one
    model, so all its members must get the same value.  Handles every node
    under ``cfg.model``, replaces the key by ``load_args``, and sets
    ``load_first`` on the one rank that loads each value ahead of the others,
    so every checkpoint is downloaded once.

    Parameters
    ----------
    cfg : DictConfig
        Campaign config; modified in place.
    member_ids : Sequence[int]
        Ensemble members this rank runs.
    ensemble_size : int
        Ensemble size ``M``.
    lead : bool
        Whether this rank is the lowest-numbered rank running these members.

    Raises
    ------
    ValueError
        If the node is a ``_target_`` block, ``M`` members cannot be shared
        evenly among the values, or this rank's members would need different
        values.
    """
    for node in list(_member_nodes(cfg.get("model"))):
        if "_target_" in node:
            raise ValueError(
                "load_args_by_member needs an 'architecture' model node; a "
                "'_target_' node has no load_args"
            )
        resolved: dict[str, Any] = {}
        first = lead
        for name, values in node.load_args_by_member.items():
            values = list(values)
            if not values or ensemble_size % len(values):
                raise ValueError(
                    f"load_args_by_member.{name}: {ensemble_size} members cannot "
                    f"be shared evenly among {len(values)} values"
                )
            blocks = {m * len(values) // ensemble_size for m in member_ids}
            if len(blocks) != 1:
                raise ValueError(
                    f"load_args_by_member.{name}: this rank's members "
                    f"{list(member_ids)} would need {len(blocks)} different "
                    "values; set scoring.online.members_per_rank to a divisor "
                    f"of {ensemble_size // len(values)}"
                )
            resolved[str(name)] = values[blocks.pop()]
            first = first and min(member_ids) % (ensemble_size // len(values)) == 0
        with open_dict(node):
            node.load_args = {**dict(node.get("load_args") or {}), **resolved}
            node.load_first = first
            del node["load_args_by_member"]
        logger.info(f"Members {list(member_ids)}: load_args {resolved}")


def load_prognostic(cfg: DictConfig, node: DictConfig | None = None) -> PrognosticModel:
    """Load the prognostic model from ``cfg.model`` or an explicit node."""
    model: PrognosticModel = load_from_node(
        node if node is not None else cfg.model, "prognostic model"
    )
    return model


def load_diagnostics(cfg: DictConfig) -> dict[str, DiagnosticModel]:
    """Load the ``diagnostics`` block as stream name to model.

    Parameters
    ----------
    cfg : DictConfig
        Config with an optional ``diagnostics`` mapping of name to model node.

    Returns
    -------
    dict[str, DiagnosticModel]
        Diagnostics keyed by the stream name the runner yields them under.
    """
    if not cfg.get("diagnostics"):
        return {}
    diagnostics: dict[str, DiagnosticModel] = {}
    for name, node in cfg.diagnostics.items():
        if str(name) == "forecast":
            raise ValueError("Diagnostic stream name 'forecast' is reserved")
        diagnostics[str(name)] = load_from_node(node, f"diagnostic '{name}'")
    return diagnostics


def load_assimilation(node: DictConfig) -> Any:
    """Load a data assimilation model from its config node (``cfg.model.da``)."""
    return load_from_node(node, "assimilation model")
