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
from omegaconf import DictConfig, ListConfig, open_dict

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
    if _sets_member_args(node):
        # Resolution replaces the key on every node it supports; one left
        # here would silently load a single checkpoint for every member.
        raise ValueError(
            f"The {kind} node sets load_args_by_member, which only prognostic "
            "model nodes of an online-scored campaign support"
        )
    if "_target_" in node:
        model = rank0_first_checked(lambda: hydra.utils.instantiate(node))
        logger.success(f"Instantiated {kind}: {type(model).__name__}")
        return model
    if "architecture" not in node:
        raise ValueError(
            f"A {kind} node needs '_target_' or 'architecture'; got keys "
            f"{list(node.keys())}"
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


def _sets_member_args(node: Any) -> bool:
    """Whether ``node`` itself has a ``load_args_by_member`` key (unresolved)."""
    if isinstance(node, DictConfig):
        return node._get_node("load_args_by_member", validate_access=False) is not None
    return isinstance(node, dict) and "load_args_by_member" in node


def _member_nodes(node: Any, path: str = "model") -> Iterator[tuple[str, DictConfig]]:
    """Every config node under ``node`` that sets ``load_args_by_member``.

    Walks the raw nodes without resolving interpolations, so a ``???`` or an
    interpolation elsewhere under ``cfg.model`` stays its own reader's concern.
    """
    if not isinstance(node, DictConfig):
        return
    if _sets_member_args(node):
        yield path, node
    for key in node.keys():
        yield from _member_nodes(
            node._get_node(key, validate_access=False), f"{path}.{key}"
        )


def has_member_load_args(cfg: DictConfig) -> bool:
    """Whether any node under ``cfg.model`` sets ``load_args_by_member``."""
    return (
        next(_member_nodes(cfg._get_node("model", validate_access=False)), None)
        is not None
    )


def member_values(cfg: DictConfig, ensemble_size: int) -> list[tuple[str, DictConfig]]:
    """Check every ``load_args_by_member`` under ``cfg.model``; return the nodes.

    The option gives each block of ensemble members its own checkpoint of a
    prognostic model.  It is accepted only on a model node (one with
    ``architecture``) other than ``cfg.model.da``: a container such as
    ``cfg.model`` of a data assimilation or StormScope campaign is never
    loaded, and the analysis of an online data assimilation forecast is
    computed once per ensemble group and shared, so per-member values would
    be ignored there.  Every key lists the same number of values, and the
    ensemble splits evenly among them.  The same checks run on every rank.

    Parameters
    ----------
    cfg : DictConfig
        Campaign config.
    ensemble_size : int
        Ensemble size ``M``.

    Returns
    -------
    list[tuple[str, DictConfig]]
        ``(path, node)`` of every node that sets the option.

    Raises
    ------
    ValueError
        On a node or value list the option does not support.
    """
    nodes = list(_member_nodes(cfg._get_node("model", validate_access=False)))
    for path, node in nodes:
        if path == "model.da":
            raise ValueError(
                "load_args_by_member is not supported on model.da: the analysis "
                "is computed once per ensemble group and shared by its members; "
                "set it on the prognostic model node instead"
            )
        if node._get_node("architecture", validate_access=False) is None:
            raise ValueError(
                f"load_args_by_member on {path} must be set on a prognostic model "
                "node, one with 'architecture' (for example model or "
                f"model.forecast), not on {path}"
            )
        by_member = node.load_args_by_member
        lengths = set()
        for name, values in by_member.items():
            if not isinstance(values, (ListConfig, list, tuple)) or not values:
                raise ValueError(
                    f"{path}.load_args_by_member.{name} must be a non-empty list "
                    f"of values, one per checkpoint; got {values!r}"
                )
            lengths.add(len(values))
        if len(lengths) != 1:
            raise ValueError(
                f"{path}.load_args_by_member: every key needs the same number "
                f"of values; got lengths {sorted(lengths)}"
            )
        (n,) = lengths
        if ensemble_size % n:
            raise ValueError(
                f"{path}.load_args_by_member: {ensemble_size} members cannot be "
                f"shared evenly among {n} values"
            )
    return nodes


def check_member_campaign(cfg: DictConfig, online: bool) -> int:
    """Refuse ``load_args_by_member`` where a campaign cannot honour it.

    Shared by ``main.py`` and ``predownload.py``, so both refuse the same
    configs.  Online scoring keeps a rank on the same members for every
    initial time; offline runs split the work by initial time, which can give
    a rank members of different checkpoints.

    Parameters
    ----------
    cfg : DictConfig
        Campaign config that sets the option somewhere under ``cfg.model``.
    online : bool
        Whether the campaign scores online.

    Returns
    -------
    int
        The ensemble size ``M``.
    """
    if not online:
        raise ValueError(
            "load_args_by_member needs scoring.mode=online: offline runs "
            "can give one rank members of different checkpoints"
        )
    ensemble_size = int(cfg.get("ensemble_size", 1) or 1)
    member_values(cfg, ensemble_size)
    return ensemble_size


def resolve_member_load_args(
    cfg: DictConfig, member_ids: Sequence[int], ensemble_size: int, lead: bool
) -> None:
    """Fold ``load_args_by_member`` into ``load_args`` for this rank's members.

    ``load_args_by_member`` lists one value of a ``load_model`` argument per
    checkpoint.  The members are shared out evenly in order: with
    ``{checkpoint_member: [1, 2, 3, 4]}`` and 16 members, members 0-3 get
    checkpoint 1, members 4-7 checkpoint 2, and so on.  A rank loads one
    model, so its ``K`` members must lie in one block: ``K`` divides the
    members per block.  Every rank carries ``K`` members, so every rank
    reaches the same verdict.  Replaces the key by ``load_args`` and sets
    ``load_first`` on the first rank of the first block with each distinct
    set of values, which loads ahead of the others so every checkpoint is
    downloaded once.

    Parameters
    ----------
    cfg : DictConfig
        Campaign config; modified in place (callers pass a copy).
    member_ids : Sequence[int]
        Ensemble members this rank runs, consecutive.
    ensemble_size : int
        Ensemble size ``M``.
    lead : bool
        Whether this rank is in the first ensemble group running these members.

    Raises
    ------
    ValueError
        As :func:`member_values`, or if the members per rank do not divide the
        members per block.
    """
    for path, node in member_values(cfg, ensemble_size):
        by_member = {str(k): list(v) for k, v in node.load_args_by_member.items()}
        n = len(next(iter(by_member.values())))
        per_block = ensemble_size // n
        if per_block % len(member_ids):
            raise ValueError(
                f"{path}.load_args_by_member: {len(member_ids)} members per rank "
                f"do not divide the {per_block} members of each of the {n} "
                f"checkpoints; set scoring.online.members_per_rank to a divisor "
                f"of {per_block}"
            )
        combos = list(zip(*by_member.values()))
        block = min(member_ids) // per_block
        resolved = dict(zip(by_member, combos[block]))
        first = lead and min(member_ids) == combos.index(combos[block]) * per_block
        with open_dict(node):
            node.load_args = {**dict(node.get("load_args") or {}), **resolved}
            node.load_first = first
            del node["load_args_by_member"]
        logger.info(f"Members {list(member_ids)}: {path} load_args {resolved}")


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
