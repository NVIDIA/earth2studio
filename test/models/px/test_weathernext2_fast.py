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

"""Numerical equality of the WeatherNext 2 fast path with unmodified upstream.

All comparisons run on CPU, where results are repeatable. On GPUs the upstream
forward pass differs from call to call at rounding level, which the network
amplifies, so equality cannot be asserted there.
"""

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
from earth2studio.models.nn import weathernext2_fast as fast  # noqa: E402
from earth2studio.utils import from_torch  # noqa: E402
from earth2studio.utils.coords import coord_array_like  # noqa: E402

TIME = np.array([np.datetime64("2024-10-07T06:00")])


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


def _input(model, seed=0):
    signature = coord_array_like(model.input_coords(), {"time": TIME})
    signature = coord_array_like(signature, {"batch": [0]})
    values = torch.randn(signature.shape, generator=torch.Generator().manual_seed(seed))
    return from_torch(values, signature).isel(batch=0, drop=True)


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


@pytest.mark.parametrize(
    "splits,k_hop,block_size,fused",
    [
        (2, 2, 16, False),
        (3, 3, 64, False),
        (3, 4, 100, False),
        (2, 1, 256, False),
        # the kernel, evaluated by plain JAX where there is no GPU
        (2, 2, 16, True),
        (3, 3, 64, True),
        (2, 1, 256, True),
    ],
)
def test_fast_transformer_matches_upstream(splits, k_hop, block_size, fused):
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
            block_size=block_size,
            fused=fused,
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
        # on a GPU, XLA and the kernel multiply in TF32 (10 bit mantissa)
        tolerance = 5e-3 if jax.devices()[0].platform == "gpu" else 2e-5
        np.testing.assert_allclose(out, ref, rtol=0, atol=tolerance * np.abs(ref).max())


@pytest.mark.parametrize("products,tolerance", [("float16", 5e-3), ("bfloat16", 5e-2)])
def test_kernel_products(products, tolerance, monkeypatch):
    """Half-precision factors in the kernel's products stay close to float32."""
    adjacency, positions = _mesh(3)
    plan = fast.tile_attention_plan(adjacency, 3, positions, 64)
    rng = np.random.default_rng(0)
    n_tiles, n_keys = plan["tiles"].shape[0], -(-adjacency.shape[0] // 32) * 32
    q = rng.standard_normal((n_tiles, 2, 64, 16)).astype(np.float32) / 4
    k = rng.standard_normal((2, n_keys, 16)).astype(np.float32)
    v = rng.standard_normal((2, n_keys, 24)).astype(np.float32)
    ref = np.asarray(fast.fused_tile_attention(q, k, v, plan))
    monkeypatch.setitem(fast.KERNEL_SETTINGS, "products", products)
    out = np.asarray(fast.fused_tile_attention(q, k, v, plan))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=0, atol=tolerance * np.abs(ref).max())
    assert not np.array_equal(out, ref)


def test_tile_attention_plan_covers_mask():
    adjacency, positions = _mesh(3)
    mask = (adjacency**3).tocsr()
    n, tile_queries = mask.shape[0], 64
    plan = fast.tile_attention_plan(adjacency, 3, positions, tile_queries)
    rebuilt = np.zeros((n + plan["padding"], -(-n // 32) * 32), dtype=bool)
    for i, (tiles, words) in enumerate(zip(plan["tiles"], plan["mask_words"])):
        assert not words[plan["counts"][i, 0] :].any()
        for tile, word in zip(tiles[: plan["counts"][i, 0]], words):
            bits = (word[:, None] >> np.arange(32, dtype=np.uint32)) & 1
            rebuilt[i * tile_queries : (i + 1) * tile_queries, tile * 32 :][:, :32] = (
                bits.astype(bool)
            )
    order = plan["order"]
    np.testing.assert_array_equal(
        rebuilt[:n, :n], mask[order][:, order].toarray().astype(bool)
    )
    assert not rebuilt[:n, n:].any()
    # padded queries attend to exactly one key
    assert (rebuilt[n:].sum(axis=1) == 1).all()


def test_block_attention_plan_covers_mask():
    adjacency, positions = _mesh(3)
    mask = (adjacency**3).tocsr()
    n, block_size = mask.shape[0], 64
    plan = fast.block_attention_plan(adjacency, 3, positions, block_size)
    allowed = np.unpackbits(plan["mask_bits"], axis=-1, count=plan["n_keys"]).astype(
        bool
    )
    rebuilt = np.zeros((n + plan["padding"], n), dtype=bool)
    for i, (keys, rows) in enumerate(zip(plan["keys"], allowed)):
        for q, row in enumerate(rows):
            rebuilt[i * block_size + q, keys[row]] = True
    order = plan["order"]
    np.testing.assert_array_equal(
        rebuilt[:n], mask[order][:, order].toarray().astype(bool)
    )
    np.testing.assert_array_equal(plan["inverse"][order], np.arange(n))


def test_cached_block_attention_plan(tmp_path):
    adjacency, positions = _mesh(2)
    args = (adjacency, 2, positions, 16)
    built = fast.cached_block_attention_plan(*args, cache_dir=str(tmp_path))
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    loaded = fast.cached_block_attention_plan(*args, cache_dir=str(tmp_path))
    direct = fast.block_attention_plan(*args)
    for plan in (built, loaded):
        assert plan["padding"] == direct["padding"]
        assert plan["n_keys"] == direct["n_keys"]
        for name in ("order", "inverse", "keys", "mask_bits"):
            np.testing.assert_array_equal(plan[name], direct[name])
    # other settings do not reuse the stored plan
    fast.cached_block_attention_plan(adjacency, 2, positions, 32, str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 2
    # a damaged file is rebuilt
    files[0].write_bytes(b"not a plan")
    again = fast.cached_block_attention_plan(*args, cache_dir=str(tmp_path))
    np.testing.assert_array_equal(again["order"], direct["order"])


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
            attn_winit_final_mult=2.0,
            ffw_winit_final_mult=2.0,
        )
        return config

    monkeypatch.setattr(module.fiddle_config_io, "get_fiddle_config_by_name", small)
    # select upstream's GPU attention fallback, which also runs on CPU
    monkeypatch.setattr(module.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_ATTENTION_BLOCK", 16)
    monkeypatch.setattr(module.WeatherNext2CyclonesMini, "FAST_ATTENTION_BLOCK", 16)
    # 684 grid points: seven blocks, the last one partly filled
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_DECODER_BLOCK", 100)
    # 162 mesh nodes and 684 grid points: several blocks, the last ones partly filled
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_ENCODER_BLOCK", 50)
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_ENCODER_POINTS", 200)
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))


def _model(cls, fast_path, track_cyclones=False, precision="float32"):
    grid = np.random.default_rng(0).random((19, 36)).astype(np.float32)
    empty = fgn.CheckPoint(params={}, description="test", license="test")
    return cls(
        empty,
        grid,
        2 * grid,
        jit_compile=True,
        track_cyclones=track_cyclones,
        fast=fast_path,
        precision=precision,
    )


@pytest.mark.parametrize("cls", [module.WeatherNext2CyclonesMini, module.WeatherNext2])
def test_fast_inputs_match_default(cls, small_config):
    model = _model(cls, True, track_cyclones=True)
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
    outputs = []
    for fast_path in (False, True):
        model = _model(module.WeatherNext2CyclonesMini, fast_path, track_cyclones)
        x = _input(model)
        packed, _ = glue.batch_func()._compress_array(model, x)
        _, inputs, targets, forcings = glue._jax_inputs(
            model, packed.isel(time=slice(0, 1)), 6, module.data_utils
        )
        # Initialise with upstream's network in both cases: the fast network
        # must accept exactly these parameters.
        reference = _model(module.WeatherNext2CyclonesMini, False, track_cyclones)
        params = jax.jit(reference._transformed.init)(
            jax.random.PRNGKey(0), inputs, targets * np.nan, forcings
        )
        model.ckpt = fgn.CheckPoint(params=params, description="test", license="test")
        model.set_rng(7)
        y, state = model.initialize(x)
        steps = [y]
        for _ in range(2):
            y, state = model.step(y, state)
            steps.append(y)
        outputs.append((steps, model.cyclone_tracks if track_cyclones else None))

    (default, default_tracks), (new, new_tracks) = outputs
    for a, b in zip(default, new):
        assert a.dims == b.dims
        for name in a.coords:
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        np.testing.assert_allclose(
            b.values, a.values, rtol=0, atol=2e-5 * np.abs(a.values).max()
        )
    # the two paths must not agree trivially
    assert not np.array_equal(default[0].values, default[1].values)
    if track_cyclones:
        assert default_tracks.equals(new_tracks)


def _fast_model_with_params(monkeypatch, direct, precision="float32"):
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_DIRECT_STEP", direct)
    model = _model(module.WeatherNext2CyclonesMini, True, precision=precision)
    x = _input(model)
    packed, _ = glue.batch_func()._compress_array(model, x)
    _, inputs, targets, forcings = glue._jax_inputs(
        model, packed.isel(time=slice(0, 1)), 6, module.data_utils
    )
    reference = _model(module.WeatherNext2CyclonesMini, False)
    params = jax.jit(reference._transformed.init)(
        jax.random.PRNGKey(0), inputs, targets * np.nan, forcings
    )
    model.ckpt = fgn.CheckPoint(params=params, description="test", license="test")
    model.set_rng(7)
    return model, x.assign_coords(marker=7).rename("weather")


@pytest.mark.slow
def test_fast_direct_step_matches_general_route(small_config, monkeypatch):
    runs = []
    for direct in (False, True):
        model, x = _fast_model_with_params(monkeypatch, direct)
        x.encoding["note"] = "kept"
        y, state = model.initialize(x)
        steps = [y]
        for _ in range(3):
            y, state = model.step(y, state)
            steps.append(y)
        assert (state["history"] is None) == direct
        # a caller-edited forecast (one variable removed) takes the general route
        edited = y.sel(variable=[v for v in y.coords["variable"].values if v != "tp06"])
        y, state = model.step(edited, state)
        assert state["history"] is not None
        steps.append(y)
        y, state = model.step(y, state)
        steps.append(y)
        runs.append(steps)

    for a, b in zip(*runs, strict=True):
        assert a.dims == b.dims and a.name == b.name == "weather"
        assert a.encoding == b.encoding == {"note": "kept"}
        assert set(a.coords) == set(b.coords)
        for name in a.coords:
            assert a.coords[name].dims == b.coords[name].dims
            np.testing.assert_array_equal(a.coords[name], b.coords[name])
        np.testing.assert_array_equal(a.values, b.values)


def test_blocked_encoder_and_decoder_are_used(small_config, monkeypatch):
    """The fast model evaluates both points-mesh networks in blocks, not upstream's way."""

    def call(self, *args, **kwargs):
        raise AssertionError("upstream's points-mesh network was used")

    # the parameters are initialised with upstream's network, before the check
    model, x = _fast_model_with_params(monkeypatch, True)
    monkeypatch.setattr(fast._PointsMeshGNN, "__call__", call)
    y, _ = model.initialize(x)
    assert np.isfinite(y.values).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "precision,kernel",
    [("float32", "interpret"), ("bfloat16", "interpret"), ("bfloat16", False)],
)
def test_kernel_and_bfloat16_are_close_to_float32(
    precision, kernel, small_config, monkeypatch
):
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_ATTENTION_TILE", 16)
    outputs = []
    for setting, use_kernel in (("float32", False), (precision, kernel)):
        monkeypatch.setattr(
            module._WeatherNext2Base, "FAST_ATTENTION_KERNEL", use_kernel
        )
        model, x = _fast_model_with_params(monkeypatch, True, setting)
        y, state = model.initialize(x)
        assert model._fast_kernel[0] == bool(use_kernel)
        steps = [y]
        for _ in range(2):
            y, state = model.step(y, state)
            steps.append(y)
        outputs.append(steps)
    tolerance = {"float32": 2e-5, "bfloat16": 5e-2}[precision]
    for a, b in zip(*outputs):
        assert b.dtype == a.dtype
        np.testing.assert_allclose(
            b.values, a.values, rtol=0, atol=tolerance * np.abs(a.values).max()
        )
    assert not np.array_equal(outputs[0][1].values, outputs[1][1].values)


def test_kernel_only_on_gpu(small_config, monkeypatch):
    # the default setting uses the kernel on CUDA devices only
    model, x = _fast_model_with_params(monkeypatch, True)
    assert module._WeatherNext2Base.FAST_ATTENTION_KERNEL is True
    model.initialize(x)
    assert model._fast_kernel == (False, True)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_compiled_kernel_on_gpu(precision, small_config, monkeypatch):
    monkeypatch.setattr(module._WeatherNext2Base, "FAST_ATTENTION_TILE", 16)
    outputs = []
    for use_kernel in (False, True):
        monkeypatch.setattr(
            module._WeatherNext2Base, "FAST_ATTENTION_KERNEL", use_kernel
        )
        model, x = _fast_model_with_params(monkeypatch, True, precision)
        model = model.to("cuda:0")
        y, state = model.initialize(x)
        assert model._fast_kernel == (use_kernel, False)
        steps = [y]
        for _ in range(2):
            y, state = model.step(y, state)
            steps.append(y)
        outputs.append([step.e2s.to_torch()[0].cpu().numpy() for step in steps])
    # both multiply in TF32 or bfloat16, in a different order
    tolerance = {"float32": 5e-3, "bfloat16": 5e-2}[precision]
    for a, b in zip(*outputs):
        np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * np.abs(a).max())
    assert not np.array_equal(outputs[0][1], outputs[1][1])


def test_precision_is_checked(small_config):
    with pytest.raises(ValueError, match="requires fast=True"):
        _model(module.WeatherNext2CyclonesMini, False, precision="bfloat16")
    with pytest.raises(ValueError, match="precision must be"):
        _model(module.WeatherNext2CyclonesMini, True, precision="float16")
