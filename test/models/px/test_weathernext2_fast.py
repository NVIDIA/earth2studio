# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical equality of the WeatherNext 2 fast path with unmodified upstream.

The network is the published one with a smaller mesh and fewer layers, and its
parameters are always initialised with upstream's modules, so that the fast
modules must accept upstream's parameters.

Equality is asserted on CPU, where results are repeatable; the models of the
tests stay on the CPU unless a test moves them. On a GPU XLA multiplies
float32 matrices in TF32 and upstream's forward pass differs from call to
call at rounding level, so tests that run there use a wider tolerance.
"""

import dataclasses
import functools
import importlib
import subprocess
import sys

import haiku as hk
import jax
import numpy as np
import pytest
import torch
from test_graphcast import _require_device
from weathernext.utils import (
    data_modalities,
    fiddle_config_io,
    mesh_transformer,
    sparse_transformer,
)
from weathernext.weathernext2 import fgn

import earth2studio.models.px.graphcast_operational as glue
import earth2studio.models.px.weathernext2_cyclones as module
from earth2studio.grids.base import E2S_CRS, E2S_GRID_ID
from earth2studio.models.conformance import check_prognostic_contract
from earth2studio.models.nn import weathernext2_fast as nn_fast
from earth2studio.utils import from_torch
from earth2studio.utils.coords import coord_array_like

TIME = np.array([np.datetime64("2024-10-07T06:00")])
ON_GPU = jax.devices()[0].platform == "gpu"
# The test mesh has 162 nodes and the test grid 684 points: these sizes give
# several blocks everywhere, the last ones partly filled. The block-sparse
# attention is plain JAX, so that equality with upstream can be asserted.
SMALL = module.FastSettings(
    attention_block=16,
    attention_kernel=False,
    decoder_block=100,
    encoder_block=50,
    sender_block=200,
)
# upstream initialises these to zero, which would hide the attention
VISIBLE_ATTENTION = dict(attn_winit_final_mult=2.0, ffw_winit_final_mult=2.0)


def _mesh(splits):
    mesh = data_modalities.TriangularMeshData.with_icosahedral_mesh(
        data=None, splits_list=[2] * splits
    )
    adjacency = mesh_transformer._get_adjacency_matrix(mesh, add_self_edges=True)
    return adjacency, nn_fast.mesh_positions(mesh)


@pytest.fixture
def small_config(monkeypatch, tmp_path):
    """Shrink the published configuration so that the real network runs in tests."""
    load = fiddle_config_io.get_fiddle_config_by_name

    def small(name):
        config = load(name)
        kwargs = config.predictor_kwargs["noisy_function_kwargs"]
        kwargs["mesh_num_splits"] = 2
        transformer = kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]
        transformer.update(num_layers=2, attention_k_hop=2, **VISIBLE_ATTENTION)
        return config

    monkeypatch.setattr(module.fiddle_config_io, "get_fiddle_config_by_name", small)
    # select upstream's GPU attention fallback, which also runs on CPU
    monkeypatch.setattr(module.jax, "default_backend", lambda: "gpu")
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))


GRID = np.random.default_rng(0).random((19, 36)).astype(np.float32)


def _checkpoint(params):
    return fgn.CheckPoint(params=params, description="test", license="test")


@functools.cache
def _upstream_params(cls, track_cyclones):
    """Parameters of the small network, initialised by upstream's modules."""
    reference = cls(_checkpoint({}), GRID, 2 * GRID, track_cyclones=track_cyclones)
    packed, _ = glue.batch_func()._compress_array(reference, _input(reference))
    _, inputs, targets, forcings = glue._jax_inputs(
        reference, packed.isel(time=slice(0, 1)), 6, module.data_utils
    )
    return jax.jit(reference._transform().init)(
        jax.random.PRNGKey(0), inputs, targets * np.nan, forcings
    )


def _model(fast=False, cls=module.WeatherNext2CyclonesMini, **kwargs):
    """Model on the 10 degree test grid with upstream-initialised parameters.

    Needs the ``small_config`` fixture.
    """
    params = _upstream_params(cls, kwargs.get("track_cyclones", False))
    model = cls(_checkpoint(params), GRID, 2 * GRID, fast=fast, **kwargs)
    model.set_rng(7)
    return model


def _input(model, times=TIME, seed=0):
    signature = coord_array_like(model.input_coords(), {"time": times})
    signature = coord_array_like(signature, {"batch": [0]})
    values = torch.randn(signature.shape, generator=torch.Generator().manual_seed(seed))
    return from_torch(values, signature).isel(batch=0, drop=True)


def _roll(model, x, n_steps):
    """The first forecast and ``n_steps`` more, and the final state."""
    y, state = model.initialize(x)
    forecasts = [y]
    for _ in range(n_steps):
        y, state = model.step(y, state)
        forecasts.append(y)
    return forecasts, state


def _assert_close(got, expected, tolerance):
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=tolerance * np.abs(expected).max()
    )


# ---- optional dependency -----------------------------------------------------
@pytest.mark.slow
def test_import_without_weathernext():
    """The models package imports when the optional dependencies are missing."""
    code = (
        "import sys; sys.modules['haiku'] = sys.modules['scipy'] = None; "
        "import earth2studio.models.px; "
        "from earth2studio.models.nn import weathernext2_fast as m; "
        "assert m.hk is None"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_upstream_private_names_exist():
    """An upstream release that renames a private helper fails here, clearly."""
    for module_name, name in nn_fast._UPSTREAM_PRIVATE:
        upstream = importlib.import_module(f"weathernext.utils.{module_name}")
        assert hasattr(upstream, name), f"weathernext.utils.{module_name}.{name}"
    gnn = nn_fast._PointsMeshGNN
    assert callable(gnn._get_edge_indices)


# ---- node order and attention plans ----------------------------------------
@pytest.mark.parametrize("n,block_size", [(100, 16), (257, 64), (64, 64), (10, 16)])
def test_compact_blocks(n, block_size):
    positions = np.random.default_rng(0).standard_normal((n, 3))
    order = nn_fast.compact_blocks(positions, block_size)
    assert sorted(order.tolist()) == list(range(n))
    # the first split separates the points along their widest coordinate
    if n > 2 * block_size:
        axis = np.argmax(np.ptp(positions, axis=0))
        half = (-(-n // block_size) // 2) * block_size
        assert (
            positions[order[:half], axis].max() <= positions[order[half:], axis].min()
        )


def _mask_of_block_plan(plan, n, block_size):
    allowed = np.unpackbits(
        plan["mask_bits"], axis=-1, count=plan["keys"].shape[1]
    ).astype(bool)
    mask = np.zeros((len(allowed) * block_size, n), dtype=bool)
    for i, (keys, rows) in enumerate(zip(plan["keys"], allowed)):
        for q, row in enumerate(rows):
            mask[i * block_size + q, keys[row]] = True
    return mask


def _mask_of_tile_plan(plan, n, tile_queries):
    n_tiles = len(plan["tiles"])
    mask = np.zeros((n_tiles * tile_queries, -(-n // 32) * 32), dtype=bool)
    for i, (tiles, words) in enumerate(zip(plan["tiles"], plan["mask_words"])):
        count = plan["counts"][i, 0]
        assert not words[count:].any()
        for tile, word in zip(tiles[:count], words):
            bits = (word[:, None] >> np.arange(32, dtype=np.uint32)) & 1
            rows = slice(i * tile_queries, (i + 1) * tile_queries)
            mask[rows, tile * 32 : (tile + 1) * 32] = bits.astype(bool)
    return mask


@pytest.mark.parametrize(
    "build,rebuild",
    [
        (nn_fast.block_attention_plan, _mask_of_block_plan),
        (nn_fast.tile_attention_plan, _mask_of_tile_plan),
    ],
)
def test_attention_plan_covers_mask(build, rebuild):
    adjacency, positions = _mesh(3)
    expected = (adjacency**3).toarray().astype(bool)
    n, block_size = len(expected), 64
    plan = build(adjacency, 3, positions, block_size)
    order = plan["order"]
    np.testing.assert_array_equal(plan["inverse"][order], np.arange(n))
    mask = rebuild(plan, n, block_size)
    np.testing.assert_array_equal(mask[:n, :n], expected[order][:, order])
    assert not mask[:n, n:].any()
    # padded queries attend to exactly one key, which keeps their softmax finite
    assert (mask[n:].sum(axis=1) == 1).all()


def test_cached_plan(tmp_path):
    adjacency, positions = _mesh(2)
    args = (nn_fast.block_attention_plan, adjacency, 2, positions, 16)
    direct = nn_fast.block_attention_plan(*args[1:])
    built = nn_fast.cached_plan(*args, cache_dir=str(tmp_path))
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    loaded = nn_fast.cached_plan(*args, cache_dir=str(tmp_path))
    for plan in (built, loaded):
        assert set(plan) == set(direct)
        for name in direct:
            np.testing.assert_array_equal(plan[name], direct[name])
    # other settings and the other kind of plan do not reuse the stored plan
    nn_fast.cached_plan(
        nn_fast.block_attention_plan, adjacency, 2, positions, 32, str(tmp_path)
    )
    nn_fast.cached_plan(
        nn_fast.tile_attention_plan, adjacency, 2, positions, 16, str(tmp_path)
    )
    assert len(list(tmp_path.iterdir())) == 3
    # a damaged or truncated file is rebuilt
    stored = files[0].read_bytes()
    for damaged in (b"not a plan", stored[: len(stored) // 2]):
        files[0].write_bytes(damaged)
        again = nn_fast.cached_plan(*args, cache_dir=str(tmp_path))
        np.testing.assert_array_equal(again["order"], direct["order"])
        assert len(files[0].read_bytes()) == len(stored)
    # without a directory nothing is read or written
    nn_fast.cached_plan(nn_fast.block_attention_plan, adjacency, 2, positions, 8)
    assert len(list(tmp_path.iterdir())) == 3


# ---- mesh attention ---------------------------------------------------------
@pytest.mark.parametrize(
    "attention,settings",
    [
        (nn_fast.BlockSparseAttention, {}),
        (nn_fast.FusedTileAttention, {"products": "tf32"}),
    ],
)
@pytest.mark.parametrize("splits,k_hop,queries", [(2, 2, 16), (3, 3, 64), (2, 1, 256)])
def test_fast_transformer_matches_upstream(attention, settings, splits, k_hop, queries):
    adjacency, positions = _mesh(splits)
    n = adjacency.shape[0]
    kwargs = dict(
        attention_k_hop=k_hop,
        mask_type="full",
        num_heads=4,
        d_model=32,
        num_layers=2,
        ffw_hidden=64,
        **VISIBLE_ATTENTION,
    )

    def upstream(attention_type):
        return hk.transform(
            lambda x, c: sparse_transformer.Transformer(
                adj_mat=adjacency, attention_type=attention_type, **kwargs
            )(x, global_norm_conditioning=c)
        )

    new = hk.transform(
        lambda x, c: nn_fast.FastTransformer(
            adj_mat=adjacency,
            positions=positions,
            # the arithmetic of XLA, so that the tolerance is that of rounding
            attention=functools.partial(attention, queries=queries, **settings),
            **kwargs,
        )(x, global_norm_conditioning=c)
    )
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, n, 32)).astype(np.float32)
    c = rng.standard_normal((2, 8)).astype(np.float32)
    key = jax.random.PRNGKey(0)
    params = upstream("mha").init(key, x, c)

    # same parameter names and shapes, so upstream checkpoints load unchanged
    new_params = new.init(key, x, c)
    assert jax.tree_util.tree_structure(params) == jax.tree_util.tree_structure(
        new_params
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(new_params)
    ):
        assert a.shape == b.shape

    out = np.asarray(new.apply(params, None, x, c))
    for attention_type in ("mha", "triblockdiag_mha"):
        ref = np.asarray(upstream(attention_type).apply(params, None, x, c))
        _assert_close(out, ref, 5e-3 if ON_GPU else 2e-5)


def test_kernel_products():
    """float16 factors in the kernel's products stay close to float32 ones."""
    adjacency, positions = _mesh(3)
    n = adjacency.shape[0]
    rng = np.random.default_rng(0)
    q = rng.standard_normal((1, n, 2, 16)).astype(np.float32) / 4
    k = rng.standard_normal((1, n, 2, 16)).astype(np.float32)
    v = rng.standard_normal((1, n, 2, 32)).astype(np.float32)
    kernel = functools.partial(nn_fast.FusedTileAttention, adjacency, 3, positions)
    ref = np.asarray(kernel(products="tf32")(q, k, v))
    out = np.asarray(kernel(products="float16")(q, k, v))
    assert out.shape == (1, n, 2, 32) and out.dtype == np.float32
    _assert_close(out, ref, 5e-3)
    assert not np.array_equal(out, ref)


def test_kernel_arguments_are_checked():
    adjacency, positions = _mesh(2)
    with pytest.raises(ValueError, match="Unknown arithmetic"):
        nn_fast.FusedTileAttention(adjacency, 2, positions, products="float8")
    # the compiled kernel cannot work on sizes that are not powers of two
    compiled = nn_fast.FusedTileAttention(adjacency, 2, positions, interpret=False)
    q = np.zeros((1, adjacency.shape[0], 2, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="powers of two"):
        compiled(q, q, q[..., :12])


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"sender_block": 0}, "positive"),
        ({"kernel_products": "bfloat16"}, "Unknown kernel_products"),
        ({"attention_kernel": "triton"}, "Unknown attention_kernel"),
        ({"decoder_block": 1e5}, "integer"),
        ({"decoder_block": -1}, "negative"),
    ],
)
def test_settings_are_checked(settings, match):
    with pytest.raises(ValueError, match=match):
        module.FastSettings(**settings)


# ---- model: inputs, steps, state --------------------------------------------
@pytest.mark.parametrize("cls", [module.WeatherNext2CyclonesMini, module.WeatherNext2])
def test_fast_inputs_match_default(cls, small_config):
    """The network sees exactly the datasets that the default path builds."""
    model = _model(SMALL, cls, track_cyclones=True)
    packed, _ = glue.batch_func()._compress_array(model, _input(model))
    _, *expected = glue._jax_inputs(
        model, packed.isel(time=slice(0, 1)), 6, module.data_utils
    )
    captured = []

    def capture(params, rng, inputs, targets, forcings):
        captured.extend((inputs, targets, forcings))
        raise StopIteration

    tensor, _ = packed.e2s.to_torch()
    progress = model._fast_progress(
        packed.time.values[0] + packed.lead_time.values[-1], 1
    )
    with pytest.raises(StopIteration):
        model._fast_apply(
            capture, None, None, jax.numpy.asarray(tensor[:, 0]), *progress
        )

    for got, ref in zip(captured, expected):
        assert list(got.data_vars) == list(ref.data_vars)
        assert set(got.coords) == set(ref.coords)
        for name in ref.coords:
            assert got.coords[name].dims == ref.coords[name].dims
            assert got.coords[name].dtype == ref.coords[name].dtype
            np.testing.assert_array_equal(got.coords[name], ref.coords[name])
        for name in ref.data_vars:
            assert got[name].dims == ref[name].dims
            assert got[name].dtype == ref[name].dtype
            np.testing.assert_array_equal(np.asarray(got[name].data), ref[name].values)


def _assert_same_forecasts(expected, forecasts, tolerance):
    for a, b in zip(expected, forecasts, strict=True):
        assert a.dims == b.dims and a.dtype == b.dtype
        for name in a.coords:
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        _assert_close(b.values, a.values, tolerance)
    # the forecast changes from step to step, so the agreement is not trivial
    assert not np.array_equal(expected[0].values, expected[1].values)


@pytest.mark.slow
@pytest.mark.parametrize("track_cyclones", [False, True])
def test_fast_step_matches_default(track_cyclones, small_config, monkeypatch):
    tracked = {False: [], True: []}
    update = module._WeatherNext2Base._update_cyclone_tracks

    def record(self, predictions, *args, **kwargs):
        if self.track_cyclones:
            tracked[self.fast].append(predictions)
        return update(self, predictions, *args, **kwargs)

    monkeypatch.setattr(module._WeatherNext2Base, "_update_cyclone_tracks", record)
    runs = []
    for fast in (False, SMALL):
        model = _model(fast, track_cyclones=track_cyclones)
        forecasts, state = _roll(model, _input(model), 2)
        runs.append(forecasts)
    _assert_same_forecasts(*runs, 2e-5)
    # the direct step would drop the cyclone fields: it is off while tracking
    assert (state["direct"] is None) == track_cyclones

    # The tracker receives the same cyclone fields on both paths (the default
    # path passes them within the whole prediction).
    assert len(tracked[False]) == len(tracked[True]) == (3 if track_cyclones else 0)
    for a, b in zip(tracked[False], tracked[True]):
        assert len(b.data_vars) > 0
        for name, field in b.data_vars.items():
            expected = a[name].transpose(*field.dims).values
            _assert_close(field.values, expected, 2e-5)
            assert expected.any()


@pytest.mark.slow
def test_fast_step_with_times_and_ensemble_matches_default(small_config):
    """Several initial times and a leading ensemble dimension, on both routes."""
    times = TIME + np.array([0, 6], dtype="timedelta64[h]")
    runs = {}
    for name, fast in (("default", False), ("fast", SMALL)):
        model = _model(fast)
        x = _input(model, times)
        # two initial times take the direct step with two keys
        runs[name, "times"], state = _roll(model, x, 2)
        assert (state["history"] is None) == bool(fast) and len(state["keys"]) == 2
        model.set_rng(7)
        members = x.expand_dims(ensemble=[0, 1]).copy()
        runs[name, "ensemble"] = _roll(model, members, 2)[0]
    for case in ("times", "ensemble"):
        _assert_same_forecasts(runs["default", case], runs["fast", case], 2e-5)


@pytest.mark.slow
@pytest.mark.parametrize(
    "settings,kwargs",
    [({"attention_block": 0}, {}), ({}, {"jit_compile": False})],
    ids=["upstream attention", "not compiled"],
)
def test_fast_variants_match_default(settings, kwargs, small_config):
    reference = _model(False)
    model = _model(dataclasses.replace(SMALL, **settings), **kwargs)
    expected, _ = _roll(reference, _input(reference), 1)
    forecasts, _ = _roll(model, _input(model), 1)
    _assert_same_forecasts(expected, forecasts, 2e-5)


@pytest.mark.slow
def test_fast_step_from_default_state(small_config):
    """A state of the default path continues on the fast path."""
    reference, model = _model(False), _model(SMALL)
    y, state = reference.initialize(_input(reference))
    expected, _ = reference.step(y, state)
    forecast, _ = model.step(y, state)
    _assert_close(forecast.values, expected.values, 2e-5)


@pytest.mark.slow
def test_fast_direct_step_matches_general_route(small_config):
    runs = []
    for direct in (False, True):
        model = _model(dataclasses.replace(SMALL, direct_step=direct))
        x = _input(model).assign_coords(marker=7).rename("weather")
        x.encoding["note"] = "kept"
        forecasts, state = _roll(model, x, 3)
        assert (state["history"] is None) == direct
        # a forecast on another grid is not advanced directly
        flipped = forecasts[-1].isel(lat=slice(None, None, -1))
        assert model._fast_direct_step(flipped, state) is None
        relabelled = forecasts[-1].copy()
        relabelled.attrs[E2S_GRID_ID] = "another grid"
        assert model._fast_direct_step(relabelled, state) is None
        # conflicting CRS metadata must be rejected by the public step
        for key in (E2S_CRS, "crs"):
            conflicting = forecasts[-1].copy()
            conflicting.attrs.pop(E2S_CRS, None)
            conflicting.attrs[key] = "EPSG:4807"
            assert model._fast_direct_step(conflicting, state) is None
            with pytest.raises(ValueError, match=E2S_CRS):
                model.step(conflicting, state)
        # an omitted default CRS is still accepted by shared validation
        implicit_crs = forecasts[-1].copy()
        implicit_crs.attrs.pop(E2S_CRS, None)
        expected, _ = model.step(forecasts[-1], state)
        actual, _ = model.step(implicit_crs, state)
        np.testing.assert_array_equal(actual.values, expected.values)
        # a caller-edited forecast (one variable removed) takes the general route
        y = forecasts[-1]
        edited = y.sel(variable=[v for v in y.coords["variable"].values if v != "tp06"])
        y, state = model.step(edited, state)
        assert state["history"] is not None
        forecasts.append(y)
        forecasts.append(model.step(y, state)[0])
        runs.append(forecasts)

    for a, b in zip(*runs, strict=True):
        assert a.dims == b.dims and a.name == b.name == "weather"
        assert a.encoding == b.encoding == {"note": "kept"}
        assert set(a.coords) == set(b.coords)
        for name in a.coords:
            assert a.coords[name].dims == b.coords[name].dims
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        np.testing.assert_array_equal(a.values, b.values)


@pytest.mark.slow
def test_fast_conformance(small_config):
    check_prognostic_contract(_model(SMALL))


# ---- encoder and decoder in blocks -------------------------------------------
@pytest.mark.slow
def test_blocked_points_mesh_gnn_matches_upstream(small_config, monkeypatch):
    """Both node sets of the encoder and of the decoder, against upstream's network."""
    blocked_call = nn_fast.BlockedPointsMeshGNN.__call__
    upstream_call = nn_fast._PointsMeshGNN.__call__
    compared = []

    def both(self, *args, **kwargs):
        blocked = blocked_call(self, *args, **kwargs)
        expected = upstream_call(self, *args, **kwargs)
        # the values exist only when the compiled step runs
        jax.debug.callback(
            lambda *arrays: compared.append([np.asarray(a) for a in arrays]),
            *(modality.data.main for modality in (*blocked, *expected)),
        )
        return blocked

    def unused(self, *args, **kwargs):
        raise AssertionError("the blocked network fell back to upstream's")

    model = _model(SMALL)
    monkeypatch.setattr(nn_fast.BlockedPointsMeshGNN, "__call__", both)
    monkeypatch.setattr(nn_fast._PointsMeshGNN, "__call__", unused)
    model.initialize(_input(model))
    jax.effects_barrier()
    assert len(compared) == 2  # the encoder and the decoder
    for mesh, points, expected_mesh, expected_points in compared:
        assert mesh.shape[0] == 162 and points.shape[0] == 684
        _assert_close(mesh, expected_mesh, 2e-5)
        _assert_close(points, expected_points, 2e-5)
        assert not np.array_equal(mesh, points[:162])


# ---- kernel and precision in the model -------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize(
    "reduced_precision,settings,tolerance",
    [
        # the kernel with the arithmetic of XLA only reorders the sums
        (False, {"attention_kernel": "interpret", "kernel_products": "tf32"}, 2e-5),
        # the kernel as shipped: float16 products
        (False, {"attention_kernel": "interpret"}, 5e-3),
        (True, {"attention_kernel": "interpret"}, 5e-2),
        (True, {}, 5e-2),
    ],
)
def test_kernel_and_bfloat16_are_close_to_float32(
    reduced_precision, settings, tolerance, small_config
):
    reference = _model(SMALL)
    model = _model(
        dataclasses.replace(SMALL, **settings), reduced_precision=reduced_precision
    )
    expected, _ = _roll(reference, _input(reference), 2)
    forecasts, _ = _roll(model, _input(model), 2)
    _assert_same_forecasts(expected, forecasts, tolerance)
    assert not np.array_equal(expected[1].values, forecasts[1].values)


@pytest.mark.slow
@pytest.mark.parametrize("reduced_precision", [False, True])
def test_compiled_kernel_on_gpu(reduced_precision, small_config):
    """The kernel as shipped (float16 products), compiled, against block-sparse."""
    _require_device(module, "cuda:0")
    runs = []
    for kernel in (False, True):
        settings = dataclasses.replace(SMALL, attention_kernel=kernel)
        model = _model(settings, reduced_precision=reduced_precision).to("cuda:0")
        forecasts, _ = _roll(model, _input(model), 2)
        runs.append([y.e2s.to_torch()[0].cpu().numpy() for y in forecasts])
    for a, b in zip(*runs, strict=True):
        _assert_close(b, a, 5e-2 if reduced_precision else 5e-3)
    assert not np.array_equal(runs[0][1], runs[1][1])


@pytest.mark.slow
def test_model_follows_device(small_config):
    """The compiled step and the parameters follow the model to another device."""
    _require_device(module, "cuda:0")
    model = _model(SMALL)
    y, state = model.initialize(_input(model))
    on_cpu = [y, model.step(y, state)[0]]
    model.to("cuda:0")
    # a state from before the move continues on the new device, directly
    moved, moved_state = model.step(y, state)
    assert moved_state["history"] is None
    _assert_close(moved.e2s.to_torch()[0].cpu().numpy(), on_cpu[1].values, 5e-3)
    # and a forecast started there
    model.set_rng(7)
    on_gpu, _ = _roll(model, _input(model), 1)
    assert set(model._fast_steps) == {False, True}
    for a, b in zip(on_cpu, on_gpu, strict=True):
        _assert_close(b.e2s.to_torch()[0].cpu().numpy(), a.values, 5e-3)


# ---- settings -----------------------------------------------------------------
def _bare(cls=module.WeatherNext2CyclonesMini, **kwargs):
    """Model without parameters, for what is decided before the network runs."""
    return cls(_checkpoint({}), GRID, 2 * GRID, **kwargs)


def test_attention_follows_device_and_settings(small_config):
    model = _bare(fast=True)
    assert model.fast and model.fast_settings == module.FastSettings()
    # the default settings use the fused kernel on CUDA devices only
    kernel = model._fast_attention(on_gpu=True)
    assert kernel.func is nn_fast.FusedTileAttention
    assert kernel.keywords["products"] == "float16"
    assert model._fast_attention(on_gpu=False).func is nn_fast.BlockSparseAttention
    # the block size is the model's own unless the settings name one
    assert model._fast_attention(on_gpu=False).keywords["queries"] == 128
    assert (
        _bare(module.WeatherNext2Cyclones, fast=True)
        ._fast_attention(on_gpu=False)
        .keywords["queries"]
        == 512
    )
    model = _bare(fast=module.FastSettings(attention_block=64, encoder_block=4096))
    assert model._fast_attention(on_gpu=False).keywords["queries"] == 64

    model = _bare(fast=module.FastSettings(attention_kernel="interpret"))
    kernel = model._fast_attention(on_gpu=False)
    assert kernel.func is nn_fast.FusedTileAttention and kernel.keywords["interpret"]

    model = _bare(fast=module.FastSettings(attention_kernel=False, attention_block=0))
    assert model._fast_attention(on_gpu=True) is None  # upstream's attention


def test_reduced_precision_is_checked():
    with pytest.raises(ValueError, match="requires fast=True"):
        _bare(reduced_precision=True)
    with pytest.raises(ValueError, match="reduced_precision must be a bool"):
        _bare(fast=True, reduced_precision="bfloat16")
