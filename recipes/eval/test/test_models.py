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

"""Model loading: every load, including the package download, runs rank 0 first,
through the collective-safe ``rank0_first_checked``."""

from __future__ import annotations

import pytest
import src.models as models
from omegaconf import OmegaConf

from earth2studio.models.px import Persistence


class _FakeAuto:
    """Stand-in for an ``AutoModelMixin`` class recording its load steps."""

    calls: list[str] = []

    @classmethod
    def load_default_package(cls) -> str:
        cls.calls.append("package")
        return "pkg"

    kwargs: dict = {}

    @classmethod
    def load_model(cls, package: str, **kwargs) -> _FakeAuto:
        cls.calls.append(f"load:{package}:{sorted(kwargs)}")
        cls.kwargs = kwargs
        return cls()


def _spy(seen: list) -> object:
    def rank0_first_checked(fn, first=None):
        result = fn()
        seen.append((type(result).__name__, list(_FakeAuto.calls)))
        return result

    return rank0_first_checked


def test_target_nodes_instantiate_inside_rank0_first(base_cfg, monkeypatch) -> None:
    seen: list = []
    monkeypatch.setattr(models, "rank0_first_checked", _spy(seen))
    model = models.load_from_node(base_cfg.model, "prognostic model")
    assert isinstance(model, Persistence)
    assert [name for name, _ in seen] == ["Persistence"]


def test_architecture_nodes_download_and_load_inside_rank0_first(monkeypatch) -> None:
    seen: list = []
    _FakeAuto.calls.clear()
    monkeypatch.setattr(models, "rank0_first_checked", _spy(seen))
    node = {"architecture": "test.test_models._FakeAuto", "load_args": {"amp": True}}
    model = models.load_from_node(node)
    assert isinstance(model, _FakeAuto)
    # Both the package lookup and load_model had run when the helper returned.
    assert seen == [("_FakeAuto", ["package", "load:pkg:['amp']"])]


def _member_cfg(values, nested: bool = False):
    node = {
        "architecture": "test.test_models._FakeAuto",
        "load_args": {"amp": True},
        "load_args_by_member": {"checkpoint_member": values},
    }
    return OmegaConf.create({"model": {"forecast": node} if nested else node})


@pytest.mark.parametrize(
    ("member_ids", "lead", "expected", "first"),
    [
        ((0, 1, 2, 3), True, 1, True),  # rank 0
        ((4, 5), True, 2, True),  # first rank of checkpoint 2
        ((6, 7), True, 2, False),  # second rank of checkpoint 2
        ((4, 5), False, 2, False),  # same members in a later ensemble group
        ((12, 13, 14, 15), True, 4, True),
    ],
)
def test_member_load_args_pick_the_block_of_the_members(
    member_ids, lead, expected, first
) -> None:
    cfg = _member_cfg([1, 2, 3, 4])
    assert models.has_member_load_args(cfg)
    models.resolve_member_load_args(cfg, member_ids, 16, lead)
    assert dict(cfg.model.load_args) == {"amp": True, "checkpoint_member": expected}
    # One rank per checkpoint downloads it ahead of the others.
    assert cfg.model.load_first is first
    assert "load_args_by_member" not in cfg.model
    assert not models.has_member_load_args(cfg)


def test_member_load_args_resolve_nested_model_nodes() -> None:
    # Data assimilation campaigns keep the forecast model under cfg.model.forecast.
    cfg = _member_cfg([1, 2], nested=True)
    models.resolve_member_load_args(cfg, (2, 3), 4, True)
    assert cfg.model.forecast.load_args.checkpoint_member == 2


@pytest.mark.parametrize(
    ("values", "member_ids", "match"),
    [([1, 2, 3], (0,), "evenly"), ([1, 2, 3, 4], (0, 1, 2), "divisor of 4")],
)
def test_member_load_args_refuse_bad_layouts(values, member_ids, match) -> None:
    with pytest.raises(ValueError, match=match):
        models.resolve_member_load_args(_member_cfg(values), member_ids, 16, True)


def test_member_load_args_refuse_target_nodes() -> None:
    cfg = OmegaConf.create(
        {"model": {"_target_": "x.Y", "load_args_by_member": {"k": [1, 2]}}}
    )
    with pytest.raises(ValueError, match="architecture"):
        models.resolve_member_load_args(cfg, (0,), 2, True)


def test_resolved_node_loads_in_the_first_half(monkeypatch) -> None:
    seen: list = []

    def rank0_first_checked(fn, first=None):
        seen.append(first)
        return fn()

    monkeypatch.setattr(models, "rank0_first_checked", rank0_first_checked)
    cfg = _member_cfg([3, 4])
    models.resolve_member_load_args(cfg, (1,), 2, True)
    models.load_from_node(cfg.model)
    assert _FakeAuto.kwargs == {"amp": True, "checkpoint_member": 4}
    assert seen == [True]


def test_unresolved_member_load_args_are_refused() -> None:
    # A node the campaign did not resolve (a diagnostic, say) must not load
    # one checkpoint silently.
    with pytest.raises(ValueError, match="load_args_by_member"):
        models.load_from_node(_member_cfg([3, 4]).model)


@pytest.mark.parametrize(
    ("model", "match"),
    [
        # A container: nothing loads cfg.model of a DA or StormScope campaign.
        (
            {
                "load_args_by_member": {"k": [1, 2]},
                "da": {"architecture": "x.DA"},
                "forecast": {"architecture": "x.Px"},
            },
            "prognostic model node",
        ),
        # The analysis is computed once per ensemble group and shared.
        (
            {
                "da": {"architecture": "x.DA", "load_args_by_member": {"k": [1, 2]}},
                "forecast": {"architecture": "x.Px"},
            },
            "model.da",
        ),
        ({"architecture": "x.Px", "load_args_by_member": {"k": "12"}}, "list"),
        ({"architecture": "x.Px", "load_args_by_member": {"k": 3}}, "list"),
        (
            {"architecture": "x.Px", "load_args_by_member": {"a": [1, 2], "b": [1]}},
            "same number",
        ),
    ],
)
def test_member_load_args_refuse_nodes_and_values(model, match) -> None:
    cfg = OmegaConf.create({"model": model})
    with pytest.raises(ValueError, match=match):
        models.resolve_member_load_args(cfg, (0,), 4, True)


def test_member_load_args_accept_stormscope_style_nested_models() -> None:
    node = {"architecture": "x.Px", "load_args_by_member": {"k": [1, 2]}}
    cfg = OmegaConf.create({"model": {"goes": node, "mrms": {"architecture": "x.M"}}})
    models.resolve_member_load_args(cfg, (2, 3), 4, True)
    assert cfg.model.goes.load_args.k == 2


def test_duplicate_values_download_once() -> None:
    # Blocks 0 and 1 share checkpoint 1: only block 0's first rank leads.
    firsts = []
    for start in (0, 2, 4, 6):
        cfg = _member_cfg([1, 1, 2, 2])
        models.resolve_member_load_args(cfg, (start, start + 1), 8, True)
        firsts.append((cfg.model.load_args.checkpoint_member, cfg.model.load_first))
    assert firsts == [(1, True), (1, False), (2, True), (2, False)]


def test_detection_does_not_resolve_other_nodes() -> None:
    # A ??? or an interpolation elsewhere under cfg.model is not read here.
    cfg = OmegaConf.create(
        {"model": {"architecture": "x.Px", "unset": "???", "ref": "${nowhere}"}}
    )
    assert not models.has_member_load_args(cfg)
    cfg.model.load_args_by_member = {"k": [1, 2]}
    assert models.has_member_load_args(cfg)


def test_target_node_with_member_load_args_is_refused() -> None:
    node = OmegaConf.create({"_target_": "x.Y", "load_args_by_member": {"k": [1]}})
    with pytest.raises(ValueError, match="load_args_by_member"):
        models.load_from_node(node)
