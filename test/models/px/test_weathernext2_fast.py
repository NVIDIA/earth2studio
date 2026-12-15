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

Equality is asserted on CPU, where results are repeatable. On a GPU XLA
multiplies float32 matrices in TF32 and upstream's forward pass differs from
call to call at rounding level, so the tolerance is wider there.
"""

import functools

import numpy as np
import pytest
import torch

pytest.importorskip("weathernext")
import haiku as hk  # noqa: E402
import jax  # noqa: E402
from weathernext.utils import (  # noqa: E402
    data_modalities,
    fiddle_config_io,
    mesh_transformer,
    sparse_transformer,
)
from weathernext.utils import model_utils as feature_utils  # noqa: E402
from weathernext.weathernext2 import fgn  # noqa: E402

import earth2studio.models.px.graphcast_operational as glue  # noqa: E402
import earth2studio.models.px.weathernext2_cyclones as module  # noqa: E402
from earth2studio.models.conformance import check_prognostic_contract  # noqa: E402
from earth2studio.models.nn import weathernext2_fast as fast  # noqa: E402
from earth2studio.utils import from_torch  # noqa: E402
from earth2studio.utils.coords import coord_array_like  # noqa: E402

TIME = np.array([np.datetime64("2024-10-07T06:00")])
ON_GPU = jax.devices()[0].platform == "gpu"
# The test mesh has 162 nodes and the test grid 684 points: these sizes give
# several blocks everywhere, the last ones partly filled.
SMALL = module.FastSettings(
    attention_block=16,
    attention_kernel=False,
    attention_tile=16,
    decoder_block=100,
    encoder_block=50,
    sender_block=200,
)


def _mesh(splits):
    mesh = data_modalities.TriangularMeshData.with_icosahedral_mesh(
        data=None, splits_list=[2] * splits
    )
    adjacency = mesh_transformer._get_adjacency_matrix(mesh, add_self_edges=True)
    positions = np.stack(
        feature_utils.lat_lon_to_cartesian(
            np.asarray(mesh.lat).reshape(-1), np.asarray(mesh.lon).reshape(-1)
        ),
        axis=-1,
    )
    return adjacency, positions


@pytest.fixture
def small_config(monkeypatch, tmp_path):
    """Shrink the published configuration so that the real network runs in tests."""
    load = fiddle_config_io.get_fiddle_config_by_name

    def small(name):
        config = load(name)
        kwargs = config.predictor_kwargs["noisy_function_kwargs"]
        kwargs["mesh_num_splits"] = 2
        transformer = kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]
        transformer.update(
            num_layers=2,
            attention_k_hop=2,
            # upstream initialises these to zero, which would hide the attention
            attn_winit_final_mult=2.0,
            ffw_winit_final_mult=2.0,
        )
        return config

    monkeypatch.setattr(module.fiddle_config_io, "get_fiddle_config_by_name", small)
    # select upstream's GPU attention fallback, which also runs on CPU
    monkeypatch.setattr(module.jax, "default_backend", lambda: "gpu")
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))


def _model(fast_path=False, cls=module.WeatherNext2CyclonesMini, **kwargs):
    """Model on the 10 degree test grid with upstream-initialised parameters."""
    grid = np.random.default_rng(0).random((19, 36)).astype(np.float32)
    empty = fgn.CheckPoint(params={}, description="test", license="test")
    model = cls(empty, grid, 2 * grid, fast=fast_path, **kwargs)
    reference = cls(
        empty, grid, 2 * grid, track_cyclones=kwargs.get("track_cyclones", False)
    )
    packed, _ = glue.batch_func()._compress_array(reference, _input(reference))
    _, inputs, targets, forcings = glue._jax_inputs(
        reference, packed.isel(time=slice(0, 1)), 6, module.data_utils
    )
    params = jax.jit(reference._transformed.init)(
        jax.random.PRNGKey(0), inputs, targets * np.nan, forcings
    )
    model.ckpt = fgn.CheckPoint(params=params, description="test", license="test")
    model.set_rng(7)
    return model


def _input(model, seed=0):
    signature = coord_array_like(model.input_coords(), {"time": TIME})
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


# ---- node order and attention plans ----------------------------------------
@pytest.mark.parametrize("n,block_size", [(100, 16), (257, 64), (64, 64), (10, 16)])
def test_compact_blocks(n, block_size):
    positions = np.random.default_rng(0).standard_normal((n, 3))
    order = fast.compact_blocks(positions, block_size)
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
        (fast.block_attention_plan, _mask_of_block_plan),
        (fast.tile_attention_plan, _mask_of_tile_plan),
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
    args = (fast.block_attention_plan, adjacency, 2, positions, 16)
    direct = fast.block_attention_plan(*args[1:])
    built = fast.cached_plan(*args, cache_dir=str(tmp_path))
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    loaded = fast.cached_plan(*args, cache_dir=str(tmp_path))
    for plan in (built, loaded):
        assert set(plan) == set(direct)
        for name in direct:
            np.testing.assert_array_equal(plan[name], direct[name])
    # other settings and the other kind of plan do not reuse the stored plan
    fast.cached_plan(
        fast.block_attention_plan, adjacency, 2, positions, 32, str(tmp_path)
    )
    fast.cached_plan(
        fast.tile_attention_plan, adjacency, 2, positions, 16, str(tmp_path)
    )
    assert len(list(tmp_path.iterdir())) == 3
    # a damaged file is rebuilt
    files[0].write_bytes(b"not a plan")
    again = fast.cached_plan(*args, cache_dir=str(tmp_path))
    np.testing.assert_array_equal(again["order"], direct["order"])


# ---- mesh attention ---------------------------------------------------------
@pytest.mark.parametrize(
    "attention", [fast.BlockSparseAttention, fast.FusedTileAttention]
)
@pytest.mark.parametrize("splits,k_hop,queries", [(2, 2, 16), (3, 3, 64), (2, 1, 256)])
def test_fast_transformer_matches_upstream(attention, splits, k_hop, queries):
    adjacency, positions = _mesh(splits)
    n = adjacency.shape[0]
    kwargs = dict(
        attention_k_hop=k_hop,
        mask_type="full",
        num_heads=4,
        d_model=32,
        num_layers=2,
        ffw_hidden=64,
        # upstream initialises these to zero, which would hide the attention
        attn_winit_final_mult=2.0,
        ffw_winit_final_mult=2.0,
    )

    def upstream(attention_type):
        return hk.transform(
            lambda x, c: sparse_transformer.Transformer(
                adj_mat=adjacency, attention_type=attention_type, **kwargs
            )(x, global_norm_conditioning=c)
        )

    new = hk.transform(
        lambda x, c: fast.FastTransformer(
            adj_mat=adjacency,
            positions=positions,
            attention=functools.partial(attention, queries=queries),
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


@pytest.mark.parametrize("products,tolerance", [("float16", 5e-3), ("bfloat16", 5e-2)])
def test_kernel_products(products, tolerance):
    """Half-precision factors in the kernel's products stay close to float32."""
    adjacency, positions = _mesh(3)
    n = adjacency.shape[0]
    rng = np.random.default_rng(0)
    q = rng.standard_normal((1, n, 2, 16)).astype(np.float32) / 4
    k = rng.standard_normal((1, n, 2, 16)).astype(np.float32)
    v = rng.standard_normal((1, n, 2, 32)).astype(np.float32)
    exact = fast.FusedTileAttention(adjacency, 3, positions, products="float32")
    half = fast.FusedTileAttention(adjacency, 3, positions, products=products)
    ref, out = np.asarray(exact(q, k, v)), np.asarray(half(q, k, v))
    assert out.shape == (1, n, 2, 32) and out.dtype == np.float32
    _assert_close(out, ref, tolerance)
    assert not np.array_equal(out, ref)
    # converting the inputs once before the kernel gives the same numbers
    once = fast.FusedTileAttention(
        adjacency, 3, positions, products=products, cast_once=True
    )
    again = np.asarray(once(q, k, v))
    assert again.dtype == np.float32
    np.testing.assert_array_equal(again, out)


def test_kernel_arguments_are_checked():
    adjacency, positions = _mesh(2)
    with pytest.raises(ValueError, match="Unknown arithmetic"):
        fast.FusedTileAttention(adjacency, 2, positions, products="float8")
    # the compiled kernel cannot work on sizes that are not powers of two
    compiled = fast.FusedTileAttention(adjacency, 2, positions, interpret=False)
    q = np.zeros((1, adjacency.shape[0], 2, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="powers of two"):
        compiled(q, q, q[..., :12])


# ---- model: inputs, steps, state --------------------------------------------
@pytest.mark.parametrize("cls", [module.WeatherNext2CyclonesMini, module.WeatherNext2])
def test_fast_inputs_match_default(cls, small_config):
    """The network sees exactly the datasets that today's path builds."""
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


@pytest.mark.slow
@pytest.mark.parametrize("track_cyclones", [False, True])
def test_fast_step_matches_default(track_cyclones, small_config):
    runs = []
    for fast_path in (False, SMALL):
        model = _model(fast_path, track_cyclones=track_cyclones)
        forecasts, _ = _roll(model, _input(model), 2)
        runs.append((forecasts, model.cyclone_tracks if track_cyclones else None))

    (default, default_tracks), (new, new_tracks) = runs
    for a, b in zip(default, new, strict=True):
        assert a.dims == b.dims
        for name in a.coords:
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        _assert_close(b.values, a.values, 2e-5)
    # the two paths must not agree trivially
    assert not np.array_equal(default[0].values, default[1].values)
    if track_cyclones:
        assert default_tracks.equals(new_tracks)


@pytest.mark.slow
def test_fast_direct_step_matches_general_route(small_config):
    runs = []
    for direct in (False, True):
        model = _model(module.FastSettings(**{**vars(SMALL), "direct_step": direct}))
        x = _input(model).assign_coords(marker=7).rename("weather")
        x.encoding["note"] = "kept"
        forecasts, state = _roll(model, x, 3)
        assert (state["history"] is None) == direct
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


def test_fast_conformance(small_config):
    check_prognostic_contract(_model(SMALL))


# ---- encoder and decoder in blocks -------------------------------------------
def test_blocked_points_mesh_gnn_matches_upstream(small_config, monkeypatch):
    """Both node sets of the encoder and of the decoder, against upstream's network."""
    blocked_call = fast.BlockedPointsMeshGNN.__call__
    upstream_call = fast._PointsMeshGNN.__call__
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
    monkeypatch.setattr(fast.BlockedPointsMeshGNN, "__call__", both)
    monkeypatch.setattr(fast._PointsMeshGNN, "__call__", unused)
    model.initialize(_input(model))
    jax.effects_barrier()
    assert len(compared) == 2  # the encoder and the decoder
    for mesh, points, expected_mesh, expected_points in compared:
        assert mesh.shape[0] == 162 and points.shape[0] == 684
        _assert_close(mesh, expected_mesh, 2e-5)
        _assert_close(points, expected_points, 2e-5)
        assert not np.array_equal(mesh, points[:162])


# ---- settings -----------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize(
    "precision,kernel",
    [("float32", "interpret"), ("bfloat16", "interpret"), ("bfloat16", False)],
)
def test_kernel_and_bfloat16_are_close_to_float32(precision, kernel, small_config):
    reference = _model(SMALL)
    settings = module.FastSettings(**{**vars(SMALL), "attention_kernel": kernel})
    model = _model(settings, precision=precision)
    expected, _ = _roll(reference, _input(reference), 2)
    forecasts, _ = _roll(model, _input(model), 2)
    for a, b in zip(expected, forecasts, strict=True):
        assert b.dtype == a.dtype
        _assert_close(b.values, a.values, 2e-5 if precision == "float32" else 5e-2)
    assert not np.array_equal(expected[1].values, forecasts[1].values)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_compiled_kernel_on_gpu(precision, small_config):
    runs = []
    for kernel in (False, True):
        settings = module.FastSettings(**{**vars(SMALL), "attention_kernel": kernel})
        model = _model(settings, precision=precision).to("cuda:0")
        forecasts, _ = _roll(model, _input(model), 2)
        runs.append([y.e2s.to_torch()[0].cpu().numpy() for y in forecasts])
    # both multiply in TF32 or bfloat16, in a different order
    for a, b in zip(*runs, strict=True):
        _assert_close(b, a, 5e-3 if precision == "float32" else 5e-2)
    assert not np.array_equal(runs[0][1], runs[1][1])


def test_attention_follows_device_and_settings(small_config):
    model = _model(True)
    assert model.fast and model.fast_settings == module.WeatherNext2CyclonesMini.FAST
    # the default settings use the fused kernel on CUDA devices only
    assert model._fast_attention(on_gpu=True).func is fast.FusedTileAttention
    assert model._fast_attention(on_gpu=False).func is fast.BlockSparseAttention
    assert model._fast_attention(on_gpu=False).keywords["queries"] == 128

    model = _model(module.FastSettings(attention_kernel="interpret"))
    kernel = model._fast_attention(on_gpu=False)
    assert kernel.func is fast.FusedTileAttention and kernel.keywords["interpret"]

    model = _model(module.FastSettings(attention_kernel=False, attention_block=0))
    assert model._fast_attention(on_gpu=True) is None  # upstream's attention


def test_precision_is_checked(small_config):
    with pytest.raises(ValueError, match="requires fast=True"):
        _model(False, precision="bfloat16")
    with pytest.raises(ValueError, match="precision must be"):
        _model(True, precision="float16")
