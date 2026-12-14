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

"""GPU-oriented replacements for parts of the WeatherNext 2 network.

The modules here compute the same function as their counterparts in the
upstream ``weathernext`` package and create Haiku parameters under the same
names, so they load the published checkpoints unchanged.

WeatherNext 2 restricts mesh attention to a neighbourhood of each node (about
8 % of the mesh). Upstream evaluates it with a TPU kernel; its GPU fallback
``triblockdiag_mha`` scores each query against three blocks as wide as the
mask bandwidth, about ten times more keys than the mask allows. The attention
here groups nodes into spatially compact blocks and scores each block of
queries only against the keys that the mask allows for any of them.

On a GPU a fused kernel (Pallas, Triton backend, NVIDIA GPUs from Ampere on)
goes further: it computes scores, softmax and the weighted sum tile by tile
without writing the scores to memory. Its matrix products run on tensor cores
in TF32, which is also what XLA uses for float32 matrix products on these GPUs
unless asked for ``precision="highest"`` (relative error about 3e-4 instead of
1e-6), so it is as exact as the rest of the network on a GPU.
"""

import functools
import hashlib
import os
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)

try:
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import scipy.sparse
    import xarray as xr
    import xarray_jax
    from jax import lax
    from jax.experimental import pallas as pl
    from weathernext.utils import (
        dense,
        mesh_transformer,
        points_mesh_gnn,
        sparse_transformer,
        typed_graph,
        update_blocks,
    )
    from weathernext.utils import model_utils as feature_utils
    from weathernext.utils import sparse_transformer_utils as transformer_utils

    _Block = sparse_transformer.Block
    _Transformer = sparse_transformer.Transformer
    _MeshSparseTransformer = mesh_transformer.MeshSparseTransformer
    _PointsMeshGNN = points_mesh_gnn.PointsMeshTypedGraphGNN
except ImportError:
    OptionalDependencyFailure("weathernext")
    hk = jax = jnp = scipy = xr = xarray_jax = None  # type: ignore[assignment]
    lax = pl = None
    dense = mesh_transformer = sparse_transformer = update_blocks = None
    points_mesh_gnn = typed_graph = None
    feature_utils = transformer_utils = None
    _Block = _Transformer = _MeshSparseTransformer = _PointsMeshGNN = object


# Bump when the layout of the plan changes, so that stored plans are not reused.
_PLAN_VERSION = 2

# Keys per tile of the fused kernel: the mask of one query for one key tile is
# one 32 bit word.
_TILE_KEYS = 32

# Settings of the fused kernel. ``products``: arithmetic of its two matrix
# products, "tf32", "float16" or "bfloat16" (all accumulate in float32).
# ``warps`` and ``stages`` are Triton's threads per block (in units of 32) and
# software pipeline depth.
KERNEL_SETTINGS: dict[str, Any] = {"warps": 4, "stages": 1, "products": "tf32"}


def compact_blocks(positions: np.ndarray, block_size: int) -> np.ndarray:
    """Order points so that consecutive runs of ``block_size`` are compact.

    Recursive coordinate bisection: the points are split at the median of
    their widest coordinate into two parts whose sizes are multiples of
    ``block_size`` (except for the remainder, which ends up in the last block).

    Parameters
    ----------
    positions : np.ndarray
        Point coordinates, shape [n, dim]
    block_size : int
        Number of points per block

    Returns
    -------
    np.ndarray
        Permutation of ``arange(n)``; block ``i`` is ``order[i * block_size:
        (i + 1) * block_size]``
    """

    def split(index: np.ndarray) -> list[np.ndarray]:
        n_blocks = -(-len(index) // block_size)
        if n_blocks <= 1:
            return [index]
        points = positions[index]
        axis = int(np.argmax(points.max(axis=0) - points.min(axis=0)))
        index = index[np.argsort(points[:, axis], kind="stable")]
        left = (n_blocks // 2) * block_size
        return split(index[:left]) + split(index[left:])

    return np.concatenate(split(np.arange(len(positions))))


def distance_shells(
    adjacency: "scipy.sparse.spmatrix", k_hop: int
) -> list["scipy.sparse.csr_matrix"]:
    """Nodes at each graph distance from every node, up to ``k_hop`` edges.

    The union of the shells is the pattern of ``adjacency ** k_hop`` that
    upstream uses as attention mask. Growing it shell by shell multiplies only
    the newest shell with the adjacency, which is much cheaper than the sparse
    matrix power.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] adjacency (self edges do not matter)
    k_hop : int
        Largest distance in edges

    Returns
    -------
    list[scipy.sparse.csr_matrix]
        ``k_hop + 1`` matrices; entry (i, j) of matrix ``d`` is set where node
        ``j`` is exactly ``d`` edges from node ``i``
    """
    edges = scipy.sparse.csr_matrix(adjacency, dtype=np.int8)
    edges.data[:] = 1
    n = edges.shape[0]
    previous = scipy.sparse.csr_matrix((n, n), dtype=np.int8)
    current = scipy.sparse.identity(n, dtype=np.int8, format="csr")
    shells = [current]
    for _ in range(k_hop):
        step = (current @ edges).tocsr()
        step.data[:] = 1
        # neighbours of a shell lie in the shell itself and its two neighbours
        new = step - step.multiply(current + previous)
        new.eliminate_zeros()
        previous, current = current, new
        shells.append(new)
    return shells


def block_attention_plan(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    block_size: int,
) -> dict[str, Any]:
    """Static gather plan for block-sparse attention within ``k_hop`` edges.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim], used to form compact blocks
    block_size : int
        Number of query nodes per block

    Returns
    -------
    dict[str, Any]
        ``order`` [n] node permutation, ``inverse`` [n] its inverse, ``keys``
        [n_blocks, n_keys] key indices (in permuted numbering) of each query
        block, ``mask_bits`` the [n_blocks, block_size, n_keys] mask packed
        along the key axis, ``n_keys`` and ``padding`` (query padding of the
        last block)
    """
    n = adjacency.shape[0]
    order = compact_blocks(positions, block_size)
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)
    shells = distance_shells(scipy.sparse.csr_matrix(adjacency)[order][:, order], k_hop)
    n_blocks = -(-n // block_size)
    key_lists, masks = [], []
    reach = np.zeros((block_size, n), dtype=bool)
    for i in range(n_blocks):
        reach[:] = False
        start, stop = i * block_size, min((i + 1) * block_size, n)
        for shell in shells:
            rows = shell[start:stop]
            reach[
                np.repeat(np.arange(stop - start), np.diff(rows.indptr)), rows.indices
            ] = True
        key_list = np.flatnonzero(reach.any(axis=0))
        key_lists.append(key_list)
        masks.append(reach[:, key_list])

    n_keys = max(len(key_list) for key_list in key_lists)
    keys = np.zeros((n_blocks, n_keys), dtype=np.int32)
    allowed = np.zeros((n_blocks, block_size, n_keys), dtype=bool)
    for i, (key_list, mask) in enumerate(zip(key_lists, masks)):
        keys[i, : len(key_list)] = key_list
        allowed[i, :, : len(key_list)] = mask
    # Padded queries of the last block attend to one key, so that their
    # (discarded) softmax stays finite.
    allowed[~allowed.any(axis=-1), 0] = True
    return {
        "order": order,
        "inverse": inverse,
        "keys": keys,
        "mask_bits": np.packbits(allowed, axis=-1),
        "n_keys": n_keys,
        "padding": n_blocks * block_size - n,
    }


def cached_block_attention_plan(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    block_size: int,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """:func:`block_attention_plan`, kept on disk between runs.

    The plan depends only on the mesh and the two settings; building it for
    the 0.25 degree mesh takes several seconds, loading it a fraction of one.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim]
    block_size : int
        Number of query nodes per block
    cache_dir : str | None, optional
        Directory for the stored plan, by default None, which builds the plan
        without reading or writing a file

    Returns
    -------
    dict[str, Any]
        The plan, see :func:`block_attention_plan`
    """
    return _stored_plan(
        "attention_plan",
        ("order", "inverse", "keys", "mask_bits", "n_keys", "padding"),
        functools.partial(
            block_attention_plan, adjacency, k_hop, positions, block_size
        ),
        (adjacency, k_hop, positions, block_size),
        cache_dir,
    )


def _stored_plan(
    prefix: str,
    names: tuple[str, ...],
    build: Callable[[], dict[str, Any]],
    key: tuple["scipy.sparse.spmatrix", int, np.ndarray, int],
    cache_dir: str | None,
) -> dict[str, Any]:
    """Load a plan from ``cache_dir`` or build and store it."""
    if cache_dir is None:
        return build()
    adjacency, k_hop, positions, size = key
    edges = scipy.sparse.csr_matrix(adjacency)
    edges.sort_indices()
    digest = hashlib.sha256()
    for part in (
        np.asarray([_PLAN_VERSION, k_hop, size, *edges.shape]),
        edges.indptr,
        edges.indices,
        np.ascontiguousarray(positions, dtype=np.float64),
    ):
        digest.update(np.ascontiguousarray(part).tobytes())
    path = os.path.join(cache_dir, f"{prefix}_{digest.hexdigest()[:24]}.npz")
    if os.path.exists(path):
        try:
            with np.load(path) as stored:
                plan = {name: stored[name] for name in names}
            for name in ("n_keys", "padding"):
                if name in plan:
                    plan[name] = int(plan[name])
            return plan
        except (OSError, KeyError, ValueError):
            pass  # unreadable or incomplete file: build the plan again
    plan = build()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        # written under another name first, so that a reader never sees half a file
        temporary = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(temporary, **{name: plan[name] for name in names})
        os.replace(temporary, path)
    except OSError:
        pass  # the cache is an optimisation only
    return plan


def tile_attention_plan(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    tile_queries: int,
) -> dict[str, Any]:
    """Static plan for :func:`fused_tile_attention` within ``k_hop`` edges.

    Nodes are ordered as in :func:`block_attention_plan`. Queries form tiles of
    ``tile_queries`` nodes and keys form tiles of 32 nodes; each query tile
    lists the key tiles that hold a key any of its queries may attend to.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim], used to form compact tiles
    tile_queries : int
        Number of query nodes per tile

    Returns
    -------
    dict[str, Any]
        ``order`` [n] node permutation, ``inverse`` [n] its inverse, ``tiles``
        [n_tiles, n_listed] indices of the key tiles of each query tile,
        ``counts`` [n_tiles, 1] how many of them are in use, ``mask_words``
        [n_tiles, n_listed, tile_queries] whose bit j says whether the query
        may attend to key j of the key tile, and ``padding`` (query padding of
        the last tile)
    """
    n = adjacency.shape[0]
    order = compact_blocks(positions, tile_queries)
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)
    shells = distance_shells(scipy.sparse.csr_matrix(adjacency)[order][:, order], k_hop)
    n_tiles = -(-n // tile_queries)
    n_key_tiles = -(-n // _TILE_KEYS)
    reach = np.zeros((tile_queries, n_key_tiles * _TILE_KEYS), dtype=bool)
    lists, words = [], []
    for i in range(n_tiles):
        reach[:] = False
        start, stop = i * tile_queries, min((i + 1) * tile_queries, n)
        for shell in shells:
            rows = shell[start:stop]
            reach[
                np.repeat(np.arange(stop - start), np.diff(rows.indptr)), rows.indices
            ] = True
        by_tile = reach.reshape(tile_queries, n_key_tiles, _TILE_KEYS)
        listed = np.flatnonzero(by_tile.any(axis=(0, 2)))
        packed = np.packbits(by_tile[:, listed], axis=-1, bitorder="little")
        lists.append(listed)
        # [listed, tile_queries]
        words.append(np.ascontiguousarray(packed).view("<u4")[..., 0].T)

    n_listed = max(len(listed) for listed in lists)
    tiles = np.zeros((n_tiles, n_listed), dtype=np.int32)
    mask_words = np.zeros((n_tiles, n_listed, tile_queries), dtype=np.uint32)
    for i, (listed, word) in enumerate(zip(lists, words)):
        tiles[i, : len(listed)] = listed
        mask_words[i, : len(listed)] = word
    # Padded queries of the last tile attend to one key, so that their
    # (discarded) softmax stays finite.
    mask_words[:, 0][~mask_words.any(axis=1)] = 1
    return {
        "order": order,
        "inverse": inverse,
        "tiles": tiles,
        "counts": np.asarray([[len(listed)] for listed in lists], dtype=np.int32),
        "mask_words": mask_words,
        "padding": n_tiles * tile_queries - n,
    }


def cached_tile_attention_plan(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    tile_queries: int,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """:func:`tile_attention_plan`, kept on disk between runs.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim]
    tile_queries : int
        Number of query nodes per tile
    cache_dir : str | None, optional
        Directory for the stored plan, by default None, which builds the plan
        without reading or writing a file

    Returns
    -------
    dict[str, Any]
        The plan, see :func:`tile_attention_plan`
    """
    return _stored_plan(
        "tile_plan",
        ("order", "inverse", "tiles", "counts", "mask_words", "padding"),
        functools.partial(
            tile_attention_plan, adjacency, k_hop, positions, tile_queries
        ),
        (adjacency, k_hop, positions, tile_queries),
        cache_dir,
    )


def fused_tile_attention(
    q: "jax.Array",
    k: "jax.Array",
    v: "jax.Array",
    plan: Mapping[str, Any],
    tf32: bool = True,
    interpret: bool | None = None,
) -> "jax.Array":
    """Masked attention in one GPU kernel, without storing scores.

    Each GPU block handles one tile of queries of one head. It walks through
    the key tiles listed for it, and for each computes the scores, masks them
    and folds them into a running softmax (maximum, normaliser and weighted
    value sum, as in FlashAttention). Only queries, keys, values and the mask
    words are read and only the result is written.

    Parameters
    ----------
    q : jax.Array
        Queries, already scaled, [n_tiles, heads, tile_queries, key_size]
    k : jax.Array
        Keys [heads, n_keys, key_size], n_keys a multiple of 32
    v : jax.Array
        Values [heads, n_keys, value_size]
    plan : Mapping[str, Any]
        Result of :func:`tile_attention_plan`
    tf32 : bool, optional
        Compute the two matrix products on tensor cores in TF32 (10 bit
        mantissa of the factors, float32 accumulation), by default True, as
        XLA does for float32 matrix products on a GPU. Without it the products
        are exact float32 and the kernel is about 25 times slower.
    interpret : bool | None, optional
        Evaluate the kernel with plain JAX instead of compiling it for the
        GPU, by default None, which does so when JAX's default device is not
        a GPU. Arrays committed to another device need an explicit value.

    Returns
    -------
    jax.Array
        [n_tiles, heads, tile_queries, value_size], float32 arithmetic, in the
        dtype of ``q``
    """
    from jax.experimental.pallas import triton as plgpu

    if interpret is None:
        interpret = jax.devices()[0].platform != "gpu"
    n_tiles, n_heads, tile_queries, key_size = q.shape
    value_size = v.shape[-1]
    n_listed = plan["tiles"].shape[1]
    products = KERNEL_SETTINGS["products"] if tf32 else "float32"
    precision = lax.Precision.HIGHEST if products == "float32" else lax.Precision.HIGH
    factor = {"float16": jnp.float16, "bfloat16": jnp.bfloat16}.get(
        products, jnp.float32
    )

    def kernel(
        q_ref: Any,
        k_ref: Any,
        v_ref: Any,
        tiles_ref: Any,
        words_ref: Any,
        count_ref: Any,
        out_ref: Any,
    ) -> None:
        q_tile = q_ref[...].astype(factor)
        bits = jnp.arange(_TILE_KEYS, dtype=jnp.uint32)[None, :]

        def one_key_tile(
            i: "jax.Array", carry: tuple["jax.Array", "jax.Array", "jax.Array"]
        ) -> tuple["jax.Array", "jax.Array", "jax.Array"]:
            top, total, acc = carry
            start = tiles_ref[i] * _TILE_KEYS
            k_tile = k_ref[pl.ds(start, _TILE_KEYS), :].astype(factor)
            v_tile = v_ref[pl.ds(start, _TILE_KEYS), :].astype(factor)
            scores = plgpu.dot(q_tile, k_tile, trans_b=True, precision=precision)
            allowed = ((words_ref[i, :][:, None] >> bits) & 1) != 0
            scores = jnp.where(allowed, scores, -1e30)
            new_top = jnp.maximum(top, scores.max(axis=1))
            decay = jnp.exp(top - new_top)
            weights = jnp.exp(scores - new_top[:, None])
            total = total * decay + weights.sum(axis=1)
            acc = acc * decay[:, None] + plgpu.dot(
                weights.astype(factor), v_tile, precision=precision
            )
            return new_top, total, acc

        init = (
            jnp.full((tile_queries,), -jnp.inf, jnp.float32),
            jnp.zeros((tile_queries,), jnp.float32),
            jnp.zeros((tile_queries, value_size), jnp.float32),
        )
        _, total, acc = lax.fori_loop(0, count_ref[0], one_key_tile, init)
        out_ref[...] = (acc / total[:, None]).astype(out_ref.dtype)

    return pl.pallas_call(
        kernel,
        grid=(n_tiles, n_heads),
        in_specs=[
            pl.BlockSpec(
                (None, None, tile_queries, key_size), lambda g, h: (g, h, 0, 0)
            ),
            pl.BlockSpec((None, k.shape[1], key_size), lambda g, h: (h, 0, 0)),
            pl.BlockSpec((None, v.shape[1], value_size), lambda g, h: (h, 0, 0)),
            pl.BlockSpec((None, n_listed), lambda g, h: (g, 0)),
            pl.BlockSpec((None, n_listed, tile_queries), lambda g, h: (g, 0, 0)),
            pl.BlockSpec((None, 1), lambda g, h: (g, 0)),
        ],
        out_specs=pl.BlockSpec(
            (None, None, tile_queries, value_size), lambda g, h: (g, h, 0, 0)
        ),
        out_shape=jax.ShapeDtypeStruct(
            (n_tiles, n_heads, tile_queries, value_size), q.dtype
        ),
        # Two pipeline stages need more shared memory than a block has with
        # tiles of 64 queries.
        compiler_params=plgpu.CompilerParams(
            num_warps=KERNEL_SETTINGS["warps"], num_stages=KERNEL_SETTINGS["stages"]
        ),
        interpret=interpret,
        name="weathernext2_tile_attention",
    )(
        q,
        k,
        v,
        jnp.asarray(plan["tiles"]),
        jnp.asarray(plan["mask_words"]),
        jnp.asarray(plan["counts"]),
    )


def tile_fused_mha(
    x: "jax.Array",
    plan: Mapping[str, Any],
    cfg: Any,
    tile_queries: int,
    interpret: bool | None = None,
) -> "jax.Array":
    """Masked multi-head self-attention with :func:`fused_tile_attention`.

    Computes the function of ``sparse_transformer.mha`` with the mask the plan
    was built from, on nodes in the plan's order, with the same parameter
    names; the matrix products of the attention run in TF32.

    Parameters
    ----------
    x : jax.Array
        Node features [batch, n, features], in the plan's node order
    plan : Mapping[str, Any]
        Result of :func:`tile_attention_plan`
    cfg : Any
        Upstream transformer configuration
    tile_queries : int
        Number of query nodes per tile
    interpret : bool | None, optional
        See :func:`fused_tile_attention`, by default None

    Returns
    -------
    jax.Array
        Attention output [batch, n, d_model]
    """
    batch, n = x.shape[:2]
    q = sparse_transformer.multihead_linear(x, "q", cfg)
    k = sparse_transformer.multihead_linear(x, "k", cfg)
    v = sparse_transformer.multihead_linear(x, "v", cfg)

    # [batch, n, heads, size] -> [tiles, batch * heads, tile_queries, size]
    q = jnp.pad(q, ((0, 0), (0, plan["padding"]), (0, 0), (0, 0)))
    q = q.reshape(batch, -1, tile_queries, cfg.num_heads, cfg.key_size)
    q = jnp.transpose(q, (1, 0, 3, 2, 4)) * cfg.key_size**-0.5
    q = q.reshape(q.shape[0], batch * cfg.num_heads, tile_queries, cfg.key_size)

    def by_head(y: "jax.Array") -> "jax.Array":
        # [batch, n, heads, size] -> [batch * heads, n padded to key tiles, size]
        y = jnp.pad(y, ((0, 0), (0, -n % _TILE_KEYS), (0, 0), (0, 0)))
        return jnp.transpose(y, (0, 2, 1, 3)).reshape(-1, y.shape[1], y.shape[3])

    out = fused_tile_attention(q, by_head(k), by_head(v), plan, interpret=interpret)
    out = out.reshape(-1, batch, cfg.num_heads, tile_queries, cfg.value_size)
    out = jnp.transpose(out, (1, 0, 3, 2, 4))
    out = out.reshape(batch, -1, cfg.num_heads * cfg.value_size)[:, :n]

    w_init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
    return hk.Linear(cfg.d_model, name="mha_final", w_init=w_init)(out)


def block_sparse_mha(
    x: "jax.Array", plan: Mapping[str, Any], cfg: Any, block_size: int
) -> "jax.Array":
    """Masked multi-head self-attention over compact blocks of nodes.

    Equal to ``sparse_transformer.mha`` with the mask the plan was built from,
    on nodes in the plan's order, and uses the same parameter names.

    Parameters
    ----------
    x : jax.Array
        Node features [batch, n, features], in the plan's node order
    plan : Mapping[str, Any]
        Result of :func:`block_attention_plan`
    cfg : Any
        Upstream transformer configuration
    block_size : int
        Number of query nodes per block

    Returns
    -------
    jax.Array
        Attention output [batch, n, d_model]
    """
    n = x.shape[1]
    q = sparse_transformer.multihead_linear(x, "q", cfg)
    k = sparse_transformer.multihead_linear(x, "k", cfg)
    v = sparse_transformer.multihead_linear(x, "v", cfg)

    q = jnp.pad(q, ((0, 0), (0, plan["padding"]), (0, 0), (0, 0)))
    # scaling the queries instead of the logits saves a pass over the logits
    q = q.reshape(q.shape[0], -1, block_size, *q.shape[2:]) * cfg.key_size**-0.5
    keys = jnp.asarray(plan["keys"])
    allowed = jnp.unpackbits(
        jnp.asarray(plan["mask_bits"]), axis=-1, count=plan["n_keys"]
    ).astype(bool)

    # k[:, keys] is [batch, n_blocks, n_keys, heads, key_size]
    logits = jnp.einsum("bnqhd,bnkhd->bnhqk", q, k[:, keys])
    logits = jnp.where(allowed[None, :, None], logits, -1e30)
    weights = transformer_utils.wrap_fn_for_upcast_downcast(logits, jax.nn.softmax)
    out = jnp.einsum("bnhqk,bnkhd->bnqhd", weights, v[:, keys])
    out = out.reshape(out.shape[0], -1, cfg.num_heads * cfg.value_size)[:, :n]

    w_init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
    return hk.Linear(cfg.d_model, name="mha_final", w_init=w_init)(out)


class FastBlock(_Block):  # type: ignore[misc,valid-type]
    """Upstream transformer block with block-sparse attention."""

    def __init__(
        self,
        cfg: Any,
        plan: Mapping[str, Any],
        block_size: int,
        name: str,
        fused: bool = False,
        interpret: bool | None = None,
    ):
        hk.Module.__init__(self, name=name)
        self._cfg = cfg
        self._plan = plan
        self._block_size = block_size
        self._attention = (
            functools.partial(tile_fused_mha, interpret=interpret)
            if fused
            else block_sparse_mha
        )

    def __call__(
        self, x: "jax.Array", global_norm_conditioning: "jax.Array"
    ) -> "jax.Array":
        def norm_conditioning_layer(y: "jax.Array") -> "jax.Array":
            return dense.LinearNormConditioning(name=self.name + "_norm_conditioning")(
                y, norm_conditioning=jnp.expand_dims(global_norm_conditioning, 1)
            )

        norm = functools.partial(
            sparse_transformer.layernorm, create_scale=False, create_offset=False
        )
        x = x + self._attention(
            norm_conditioning_layer(norm(x)), self._plan, self._cfg, self._block_size
        )
        x = x + sparse_transformer.ffw(norm_conditioning_layer(norm(x)), self._cfg)
        return x


class FastTransformer(_Transformer):  # type: ignore[misc,valid-type]
    """Upstream mesh transformer with block-sparse attention.

    Parameters
    ----------
    adj_mat : scipy.sparse.csr_matrix
        Mesh adjacency with self edges, [n, n]
    positions : np.ndarray
        Node coordinates [n, 3], used to form compact blocks
    attention_k_hop : int
        Attention reaches nodes within this many mesh edges
    block_size : int, optional
        Query nodes per attention block, by default 256; per query tile of the
        kernel with ``fused``
    cache_dir : str | None, optional
        Directory to keep the attention plan in between runs, by default None
    fused : bool, optional
        Use the fused kernel, see :func:`fused_tile_attention`, by default
        False
    interpret : bool | None, optional
        Evaluate the kernel by plain JAX, see :func:`fused_tile_attention`
    name : str, optional
        Module name; the default matches upstream's so that checkpoints load
    **kwargs
        Remaining upstream transformer settings (sizes, initialisers); the
        attention kernel settings among them are not used
    """

    def __init__(
        self,
        adj_mat: "scipy.sparse.csr_matrix",
        positions: np.ndarray,
        attention_k_hop: int,
        block_size: int = 256,
        cache_dir: str | None = None,
        fused: bool = False,
        interpret: bool | None = None,
        name: str = "transformer",
        **kwargs: Any,
    ):
        hk.Module.__init__(self, name=name)
        kwargs.pop("attention_type", None)
        self._block_size = block_size
        self._fused = fused
        self._interpret = interpret
        make_plan = cached_tile_attention_plan if fused else cached_block_attention_plan
        self._plan = make_plan(
            adj_mat, attention_k_hop, positions, block_size, cache_dir
        )
        self._cfg = sparse_transformer._ModelConfig(
            mask_block_size=block_size, attention_type="mha", **kwargs
        )

    def __call__(
        self, node_features: "jax.Array", global_norm_conditioning: "jax.Array"
    ) -> "jax.Array":
        x = node_features[:, jnp.asarray(self._plan["order"])]
        for i_layer in range(self._cfg.num_layers):
            x = FastBlock(
                self._cfg,
                self._plan,
                self._block_size,
                name="block_%02d" % i_layer,
                fused=self._fused,
                interpret=self._interpret,
            )(x, global_norm_conditioning=global_norm_conditioning)
        x = dense.LinearNormConditioning(name=self.name + "_final_norm_conditioning")(
            sparse_transformer.layernorm(x, create_scale=False, create_offset=False),
            norm_conditioning=jnp.expand_dims(global_norm_conditioning, 1),
        )
        return x[:, jnp.asarray(self._plan["inverse"])]


@check_optional_dependencies()
class FastMeshSparseTransformer(_MeshSparseTransformer):  # type: ignore[misc,valid-type]
    """Drop-in for upstream's ``MeshSparseTransformer`` using :class:`FastTransformer`.

    Parameters
    ----------
    name : str
        Module name, as upstream
    mesh_name : str, optional
        Name of the mesh modality, by default "mesh"
    transformer_kwargs : Mapping[str, Any]
        Settings of the upstream transformer
    block_size : int, optional
        Query nodes per block of the block-sparse attention, by default 256
    cache_dir : str | None, optional
        Directory to keep the attention plan in between runs, by default None
    fused : bool | Callable[[], bool], optional
        Use the fused kernel instead, by default False. A callable is read
        when the network is traced, for a choice that depends on the device.
    interpret : bool | None | Callable[[], bool | None], optional
        Evaluate the kernel by plain JAX, see :func:`fused_tile_attention`
    tile_queries : int, optional
        Query nodes per tile of the kernel, by default 64
    """

    def __init__(
        self,
        *,
        name: str,
        mesh_name: str = "mesh",
        transformer_kwargs: Mapping[str, Any],
        block_size: int = 256,
        cache_dir: str | None = None,
        fused: bool | Callable[[], bool] = False,
        interpret: bool | None | Callable[[], bool | None] = None,
        tile_queries: int = 64,
    ):
        super().__init__(
            name=name, mesh_name=mesh_name, transformer_kwargs=transformer_kwargs
        )
        self._block_size = block_size
        self._cache_dir = cache_dir
        self._fused = fused
        self._interpret = interpret
        self._tile_queries = tile_queries

    def __call__(
        self,
        triangular_mesh_data: Any,
        global_data: Any = None,
        is_training: bool | None = None,
    ) -> Any:
        features, norm_conditioning, _ = update_blocks.separate_combined_arrays(
            triangular_mesh_data
        )
        if norm_conditioning is not None:
            raise NotImplementedError("Spatial norm conditioning is not supported.")
        global_norm_conditioning = None
        if global_data is not None:
            global_main, global_norm_conditioning, _ = (
                update_blocks.separate_combined_arrays(global_data)
            )
            if global_main is not None:
                raise NotImplementedError("Global main inputs are not supported.")
        if features.ndim != 3:
            raise ValueError(f"Expected mesh features of rank 3, got {features.ndim}.")

        adj_mat = mesh_transformer._get_adjacency_matrix(
            triangular_mesh_data=triangular_mesh_data, add_self_edges=True
        )
        positions = np.stack(
            feature_utils.lat_lon_to_cartesian(
                np.asarray(triangular_mesh_data.lat).reshape(-1),
                np.asarray(triangular_mesh_data.lon).reshape(-1),
            ),
            axis=-1,
        )
        fused = self._fused() if callable(self._fused) else self._fused
        interpret = self._interpret() if callable(self._interpret) else self._interpret
        transformer = FastTransformer(
            adj_mat=adj_mat,
            positions=positions,
            block_size=self._tile_queries if fused else self._block_size,
            cache_dir=self._cache_dir,
            fused=fused,
            interpret=interpret,
            **self._transformer_kwargs,
        )
        # [node, batch, features] -> [batch, node, features] and back
        outputs = transformer(
            jnp.transpose(features, axes=[1, 0, 2]),
            global_norm_conditioning=global_norm_conditioning,
        )
        return update_blocks.update_main_data(
            triangular_mesh_data, jnp.transpose(outputs, axes=[1, 0, 2])
        )


def use_fast_mesh_transformer(
    mesh_model_ctor: "functools.partial[Any]",
    block_size: int = 256,
    cache_dir: str | None = None,
    fused: bool | Callable[[], bool] = False,
    interpret: bool | None | Callable[[], bool | None] = None,
    tile_queries: int = 64,
) -> Callable[..., Any]:
    """Swap upstream's mesh transformer constructor for the fast one.

    Parameters
    ----------
    mesh_model_ctor : functools.partial
        ``functools.partial`` of upstream's ``MeshSparseTransformer`` from the
        model configuration
    block_size : int, optional
        Query nodes per attention block, by default 256
    cache_dir : str | None, optional
        Directory to keep the attention plan in between runs, by default None
    fused : bool | Callable[[], bool], optional
        Use the fused kernel instead of the block-sparse attention, by default
        False; a callable is read when the network is traced
    interpret : bool | None | Callable[[], bool | None], optional
        Evaluate the kernel by plain JAX, see :func:`fused_tile_attention`
    tile_queries : int, optional
        Query nodes per tile of the kernel, by default 64

    Returns
    -------
    Callable[..., Any]
        Constructor of :class:`FastMeshSparseTransformer` with the same settings
    """
    if getattr(mesh_model_ctor, "func", None) is not _MeshSparseTransformer:
        raise ValueError("Expected a partial of weathernext's MeshSparseTransformer")
    return functools.partial(
        FastMeshSparseTransformer,
        *mesh_model_ctor.args,
        **{
            **mesh_model_ctor.keywords,
            "block_size": block_size,
            "cache_dir": cache_dir,
            "fused": fused,
            "interpret": interpret,
            "tile_queries": tile_queries,
        },
    )


def draw_noise_in_float32(noise_generator: Callable[..., Any]) -> Callable[..., Any]:
    """Make a WeatherNext 2 noise generator independent of the compute dtype.

    Upstream draws the noise in the dtype of the inputs. Under bfloat16 the
    same key then gives other numbers than under float32, that is another
    ensemble member. Drawing in float32 and casting keeps the member.

    Parameters
    ----------
    noise_generator : Callable[..., Any]
        Upstream noise generator, called as
        ``noise_generator(inputs, forcings, default_dtype=..., **kwargs)``

    Returns
    -------
    Callable[..., Any]
        Generator with the same interface
    """

    def draw(
        inputs: "xr.Dataset", forcings: "xr.Dataset", default_dtype: Any, **kwargs: Any
    ) -> tuple["xr.Dataset", "xr.Dataset"]:
        inputs, forcings = noise_generator(
            inputs, forcings, default_dtype=jnp.float32, **kwargs
        )
        return inputs.astype(default_dtype), forcings.astype(default_dtype)

    return draw


@check_optional_dependencies()
class BlockedMeshToPointsGNN(_PointsMeshGNN):  # type: ignore[misc,valid-type]
    """Upstream's mesh-to-points graph network, evaluated in blocks of points.

    Upstream builds every per-edge tensor for all edges at once; for the
    0.25 degree grid three such tensors of 8.9 GiB are alive together and set
    the memory peak of the whole model. Each point receives from a fixed
    number of mesh nodes and no point depends on another, so the same
    sub-modules can be applied to one block of points after the other.

    Applies to graphs from the mesh to the points in which every point has the
    same number of incoming edges; anything else is passed to upstream.

    Parameters
    ----------
    block_points : int, optional
        Points per block, by default 32768
    **kwargs
        Arguments of upstream's ``PointsMeshTypedGraphGNN``
    """

    # Sub-modules made in the constructor are named as if made in the call,
    # as upstream does, so that their parameters keep upstream's names.
    @hk.name_like("__call__")
    def __init__(self, *, block_points: int = 32768, **kwargs: Any):
        super().__init__(**kwargs)
        self._block_points = block_points

    def __call__(
        self,
        triangular_mesh_data: Any,
        lat_lon_points_data: Any,
        global_data: Any = None,
        is_training: bool = False,
    ) -> tuple[Any, Any]:
        def upstream() -> tuple[Any, Any]:
            return _PointsMeshGNN.__call__(
                self,
                triangular_mesh_data,
                lat_lon_points_data,
                global_data,
                is_training,
            )

        if not self._is_mesh_to_points or self._stacked_points_inputs:
            return upstream()
        mesh_main, mesh_norm, _ = update_blocks.separate_combined_arrays(
            triangular_mesh_data
        )
        points_main, points_norm, _ = update_blocks.separate_combined_arrays(
            lat_lon_points_data
        )
        if mesh_norm is not None or points_norm is not None:
            raise NotImplementedError("Spatial norm conditioning is not supported.")
        global_conditioning = None
        if global_data is not None:
            global_main, global_conditioning, _ = (
                update_blocks.separate_combined_arrays(global_data)
            )
            if global_main is not None:
                raise NotImplementedError("Global main inputs are not supported.")

        # The graph, exactly as upstream builds it
        point_lat, point_lon = (
            points_mesh_gnn._get_static_lat_lon_removing_trailing_padding(
                lat_lon_points_data
            )
        )
        mesh_lat, mesh_lon = (
            points_mesh_gnn._get_static_lat_lon_removing_trailing_padding(
                triangular_mesh_data
            )
        )
        point_index, mesh_index = self._get_edge_indices(
            point_lat, point_lon, mesh_lat, mesh_lon, triangular_mesh_data.finest_faces
        )
        sorting = np.argsort(point_index)
        senders, receivers = mesh_index[sorting], point_index[sorting]
        n_points = points_main.shape[0]
        per_point = np.bincount(receivers, minlength=n_points)
        k = int(per_point[0])
        if (
            k == 0
            or np.any(per_point != k)
            or len(point_lat) != n_points
            or n_points <= self._block_points
        ):
            return upstream()

        raw = feature_utils.get_edge_features(
            sender_lat=triangular_mesh_data.lat.squeeze(1),
            sender_lon=triangular_mesh_data.lon.squeeze(1),
            receiver_lat=lat_lon_points_data.lat.squeeze(1),
            receiver_lon=lat_lon_points_data.lon.squeeze(1),
            sender_indices=senders,
            receiver_indices=receivers,
            **self._spatial_edge_features_kwargs,
        )
        raw = (
            xr.Dataset(
                {
                    name: xr.DataArray(value[:, None], dims=("points", "batch"))
                    for name, value in raw.items()
                }
            )
            .astype(mesh_main.dtype)
            .to_dataarray(dim="feature")
        )
        feature_names = raw.coords["feature"].values
        raw = np.asarray(raw.transpose("points", "batch", "feature").values)

        # Blocks of points; the last one is filled up with points that read
        # mesh node 0 and are dropped again.
        block = self._block_points
        n_blocks = -(-n_points // block)
        fill = n_blocks * block - n_points
        raw = np.pad(raw, ((0, fill * k), (0, 0), (0, 0)))
        senders = np.pad(senders, (0, fill * k)).astype(np.int32)
        points = jnp.pad(points_main, ((0, fill),) + ((0, 0),) * (points_main.ndim - 1))
        local_receivers: np.ndarray = np.repeat(np.arange(block), k)

        batch_size = max(
            triangular_mesh_data.point_dims_shape[1],
            lat_lon_points_data.point_dims_shape[1],
        )
        mesh_features = points_mesh_gnn._broadcast_batch_dim(
            mesh_main, batch_size, np_=jnp
        )
        network_conditioning = (
            None
            if global_conditioning is None
            else jnp.expand_dims(global_conditioning, axis=0)
        )
        n_mesh = mesh_features.shape[0]
        edge_key = typed_graph.EdgeSetKey(
            "mesh_to_points_nodes",
            (points_mesh_gnn.MESH_NODES_NAME, points_mesh_gnn.POINT_NODES_NAME),
        )

        def one_block(_: None, inputs: tuple) -> tuple[None, "jax.Array"]:
            block_points, block_senders, block_raw = inputs
            spatial = xarray_jax.DataArray(
                jnp.moveaxis(block_raw, -1, 0),
                dims=("feature", "points", "batch"),
                coords={"feature": feature_names},
            )
            edges = self._edge_encoder_dense(dict(spatial=spatial), global_conditioning)
            graph = typed_graph.TypedGraph(
                context=typed_graph.Context(n_graph=np.array([1]), features=()),
                nodes={
                    points_mesh_gnn.MESH_NODES_NAME: typed_graph.NodeSet(
                        n_node=np.array([n_mesh]), features=mesh_features
                    ),
                    points_mesh_gnn.POINT_NODES_NAME: typed_graph.NodeSet(
                        n_node=np.array([block]),
                        features=points_mesh_gnn._broadcast_batch_dim(
                            block_points, batch_size, np_=jnp
                        ),
                    ),
                },
                edges={
                    edge_key: typed_graph.EdgeSet(
                        n_edge=np.array([block * k]),
                        indices=typed_graph.EdgesIndices(
                            senders=block_senders, receivers=local_receivers
                        ),
                        features=points_mesh_gnn._broadcast_batch_dim(
                            edges, batch_size, np_=jnp
                        ),
                    )
                },
            )
            updated = self._typed_graph_gnn(graph, network_conditioning)
            return None, updated.nodes[points_mesh_gnn.POINT_NODES_NAME].features

        _, updated_points = hk.scan(
            one_block,
            None,
            (
                points.reshape(n_blocks, block, *points.shape[1:]),
                jnp.asarray(senders.reshape(n_blocks, block * k)),
                jnp.asarray(raw.reshape(n_blocks, block * k, *raw.shape[1:])),
            ),
        )
        updated_points = updated_points.reshape(-1, *updated_points.shape[2:])[
            :n_points
        ]
        # Upstream also returns updated mesh features; nothing reads them for a
        # mesh-to-points graph, and they are not computed here.
        return triangular_mesh_data, update_blocks.update_main_data(
            lat_lon_points_data, updated_points
        )


@check_optional_dependencies()
class BlockedPointsToMeshGNN(_PointsMeshGNN):  # type: ignore[misc,valid-type]
    """Upstream's points-to-mesh graph network, evaluated in blocks.

    With one message passing step the network is two independent parts: each
    mesh node is updated from the edges it receives, and each point from its
    own features. The first part runs over blocks of mesh nodes with their
    incoming edges, the second over blocks of points, so that no per-edge or
    per-point activation needs to exist for the whole grid at once. Both use
    upstream's sub-modules on small graphs; the part of the network that a
    pass does not need is not computed, since nothing reads its result.
    Measured at 0.25 degree on an RTX A6000 with the fused attention kernel
    and the blocked decoder: runs with 12 GiB instead of 20, 9 % slower.

    Applies to graphs from the points to the mesh with one message passing
    step; anything else is passed to upstream.

    Parameters
    ----------
    block_mesh_nodes : int, optional
        Mesh nodes per block (each has about 40 incoming edges on the
        0.25 degree grid), by default 2048
    block_points : int, optional
        Points per block of the point update, by default 65536
    **kwargs
        Arguments of upstream's ``PointsMeshTypedGraphGNN``
    """

    @hk.name_like("__call__")
    def __init__(
        self, *, block_mesh_nodes: int = 2048, block_points: int = 65536, **kwargs: Any
    ):
        super().__init__(**kwargs)
        self._block_mesh_nodes = block_mesh_nodes
        self._block_points = block_points

    def __call__(
        self,
        triangular_mesh_data: Any,
        lat_lon_points_data: Any,
        global_data: Any = None,
        is_training: bool = False,
    ) -> tuple[Any, Any]:
        def upstream() -> tuple[Any, Any]:
            return _PointsMeshGNN.__call__(
                self,
                triangular_mesh_data,
                lat_lon_points_data,
                global_data,
                is_training,
            )

        gnn = self._deep_gnn_kwargs
        if (
            not self._is_points_to_mesh
            or self._stacked_points_inputs
            or gnn.get("num_message_passing_steps") != 1
            or gnn.get("num_processor_repetitions", 1) != 1
        ):
            return upstream()
        mesh_main, mesh_norm, _ = update_blocks.separate_combined_arrays(
            triangular_mesh_data
        )
        points_main, points_norm, _ = update_blocks.separate_combined_arrays(
            lat_lon_points_data
        )
        if mesh_norm is not None or points_norm is not None:
            raise NotImplementedError("Spatial norm conditioning is not supported.")
        global_conditioning = None
        if global_data is not None:
            global_main, global_conditioning, _ = (
                update_blocks.separate_combined_arrays(global_data)
            )
            if global_main is not None:
                raise NotImplementedError("Global main inputs are not supported.")

        # The graph, exactly as upstream builds it: edges sorted by receiver
        point_lat, point_lon = (
            points_mesh_gnn._get_static_lat_lon_removing_trailing_padding(
                lat_lon_points_data
            )
        )
        mesh_lat, mesh_lon = (
            points_mesh_gnn._get_static_lat_lon_removing_trailing_padding(
                triangular_mesh_data
            )
        )
        point_index, mesh_index = self._get_edge_indices(
            point_lat, point_lon, mesh_lat, mesh_lon, triangular_mesh_data.finest_faces
        )
        sorting = np.argsort(mesh_index)
        senders, receivers = point_index[sorting], mesh_index[sorting]
        n_points, n_mesh = points_main.shape[0], mesh_main.shape[0]
        block = self._block_mesh_nodes
        if (
            len(point_lat) != n_points
            or len(mesh_lat) != n_mesh
            or n_mesh <= block
            or n_points <= self._block_points
        ):
            return upstream()

        raw = feature_utils.get_edge_features(
            sender_lat=lat_lon_points_data.lat.squeeze(1),
            sender_lon=lat_lon_points_data.lon.squeeze(1),
            receiver_lat=triangular_mesh_data.lat.squeeze(1),
            receiver_lon=triangular_mesh_data.lon.squeeze(1),
            sender_indices=senders,
            receiver_indices=receivers,
            **self._spatial_edge_features_kwargs,
        )
        raw = (
            xr.Dataset(
                {
                    name: xr.DataArray(value[:, None], dims=("points", "batch"))
                    for name, value in raw.items()
                }
            )
            .astype(mesh_main.dtype)
            .to_dataarray(dim="feature")
        )
        feature_names = raw.coords["feature"].values
        raw = np.asarray(raw.transpose("points", "batch", "feature").values)

        # Blocks of mesh nodes; the edges of a block are contiguous.
        n_blocks = -(-n_mesh // block)
        bounds = np.asarray(np.searchsorted(receivers, np.arange(n_blocks + 1) * block))

        batch_size = max(
            triangular_mesh_data.point_dims_shape[1],
            lat_lon_points_data.point_dims_shape[1],
        )
        mesh_features = points_mesh_gnn._broadcast_batch_dim(
            mesh_main, batch_size, np_=jnp
        )
        point_features = points_mesh_gnn._broadcast_batch_dim(
            points_main, batch_size, np_=jnp
        )
        network_conditioning = (
            None
            if global_conditioning is None
            else jnp.expand_dims(global_conditioning, axis=0)
        )
        edge_key = typed_graph.EdgeSetKey(
            "points_to_mesh_nodes",
            (points_mesh_gnn.POINT_NODES_NAME, points_mesh_gnn.MESH_NODES_NAME),
        )

        def encode_edges(values: "jax.Array") -> "jax.Array":
            spatial = xarray_jax.DataArray(
                jnp.moveaxis(values, -1, 0),
                dims=("feature", "points", "batch"),
                coords={"feature": feature_names},
            )
            edges = self._edge_encoder_dense(dict(spatial=spatial), global_conditioning)
            return points_mesh_gnn._broadcast_batch_dim(edges, batch_size, np_=jnp)

        def graph(
            mesh: "jax.Array",
            points: "jax.Array",
            edges: "jax.Array",
            edge_senders: Any,
            edge_receivers: Any,
        ) -> Any:
            return typed_graph.TypedGraph(
                context=typed_graph.Context(n_graph=np.array([1]), features=()),
                nodes={
                    points_mesh_gnn.MESH_NODES_NAME: typed_graph.NodeSet(
                        n_node=np.array([mesh.shape[0]]), features=mesh
                    ),
                    points_mesh_gnn.POINT_NODES_NAME: typed_graph.NodeSet(
                        n_node=np.array([points.shape[0]]), features=points
                    ),
                },
                edges={
                    edge_key: typed_graph.EdgeSet(
                        n_edge=np.array([edges.shape[0]]),
                        indices=typed_graph.EdgesIndices(
                            senders=edge_senders, receivers=edge_receivers
                        ),
                        features=edges,
                    )
                },
            )

        # 1. mesh nodes: each block with the points its edges come from, one
        # point node per edge. Upstream's aggregation needs edge indices that
        # are known when the function is compiled, and blocks differ in their
        # edges, so this is a plain loop over blocks and not a scan.
        mesh_parts = []
        for i in range(n_blocks):
            start, stop = int(bounds[i]), int(bounds[i + 1])
            updated = self._typed_graph_gnn(
                graph(
                    mesh_features[i * block : (i + 1) * block],
                    point_features[senders[start:stop]],
                    encode_edges(jnp.asarray(raw[start:stop])),
                    np.arange(stop - start),
                    receivers[start:stop] - i * block,
                ),
                network_conditioning,
            )
            mesh_parts.append(updated.nodes[points_mesh_gnn.MESH_NODES_NAME].features)
        updated_mesh = jnp.concatenate(mesh_parts, axis=0)

        # 2. points: blocks of points with a one-node, one-edge mesh side
        point_block = self._block_points
        n_point_blocks = -(-n_points // point_block)
        point_fill = n_point_blocks * point_block - n_points
        points_padded = jnp.pad(
            point_features, ((0, point_fill),) + ((0, 0),) * (point_features.ndim - 1)
        )
        one_edge = jnp.asarray(raw[:1])
        zero: np.ndarray = np.zeros(1, dtype=np.int32)

        def points_block(_: None, points: "jax.Array") -> tuple[None, "jax.Array"]:
            updated = self._typed_graph_gnn(
                graph(mesh_features[:1], points, encode_edges(one_edge), zero, zero),
                network_conditioning,
            )
            return None, updated.nodes[points_mesh_gnn.POINT_NODES_NAME].features

        _, updated_points = hk.scan(
            points_block,
            None,
            points_padded.reshape(
                n_point_blocks, point_block, *points_padded.shape[1:]
            ),
        )
        updated_points = updated_points.reshape(-1, *updated_points.shape[2:])[
            :n_points
        ]
        return (
            update_blocks.update_main_data(triangular_mesh_data, updated_mesh),
            update_blocks.update_main_data(lat_lon_points_data, updated_points),
        )


def use_blocked_points_to_mesh(
    model_ctor: "functools.partial[Any]",
    block_mesh_nodes: int = 2048,
    block_points: int = 65536,
) -> Callable[..., Any]:
    """Swap upstream's points-to-mesh graph network constructor for the blocked one.

    Parameters
    ----------
    model_ctor : functools.partial
        ``functools.partial`` of upstream's ``PointsMeshTypedGraphGNN`` from the
        model configuration
    block_mesh_nodes : int, optional
        Mesh nodes per block, by default 2048
    block_points : int, optional
        Points per block of the point update, by default 65536

    Returns
    -------
    Callable[..., Any]
        Constructor of :class:`BlockedPointsToMeshGNN` with the same settings
    """
    if getattr(model_ctor, "func", None) is not _PointsMeshGNN:
        raise ValueError("Expected a partial of weathernext's PointsMeshTypedGraphGNN")
    return functools.partial(
        BlockedPointsToMeshGNN,
        *model_ctor.args,
        **{
            **model_ctor.keywords,
            "block_mesh_nodes": block_mesh_nodes,
            "block_points": block_points,
        },
    )


def use_blocked_mesh_to_points(
    model_ctor: "functools.partial[Any]", block_points: int = 32768
) -> Callable[..., Any]:
    """Swap upstream's mesh-to-points graph network constructor for the blocked one.

    Parameters
    ----------
    model_ctor : functools.partial
        ``functools.partial`` of upstream's ``PointsMeshTypedGraphGNN`` from the
        model configuration
    block_points : int, optional
        Points per block, by default 32768

    Returns
    -------
    Callable[..., Any]
        Constructor of :class:`BlockedMeshToPointsGNN` with the same settings
    """
    if getattr(model_ctor, "func", None) is not _PointsMeshGNN:
        raise ValueError("Expected a partial of weathernext's PointsMeshTypedGraphGNN")
    return functools.partial(
        BlockedMeshToPointsGNN,
        *model_ctor.args,
        **{**model_ctor.keywords, "block_points": block_points},
    )
