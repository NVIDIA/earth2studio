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

"""GPU-oriented WeatherNext 2 attention, blocked graph networks, and noise helpers.

Replacements preserve upstream Haiku parameter names for checkpoint loading.
Targets ``weathernext`` revision 9c034db, including its private helpers.
"""

import abc
import dataclasses
import functools
import hashlib
import os
import zipfile
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal, NamedTuple, get_args

import numpy as np
import xarray as xr
from loguru import logger

from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)

try:
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import scipy.sparse
    import xarray_jax
    from jax import lax
    from weathernext.utils import (
        dense,
        gather_scatter_ops,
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
    _named_like_call = hk.name_like("__call__")
except ImportError:
    OptionalDependencyFailure("weathernext")
    hk = jax = jnp = scipy = xarray_jax = lax = None  # type: ignore[assignment]
    dense = mesh_transformer = sparse_transformer = update_blocks = None
    gather_scatter_ops = points_mesh_gnn = typed_graph = None
    feature_utils = transformer_utils = None
    _Block = _Transformer = _MeshSparseTransformer = _PointsMeshGNN = object

    def _named_like_call(method: Callable[..., Any]) -> Callable[..., Any]:
        return method


KernelProducts = Literal["float16", "tf32"]

_UPSTREAM_PRIVATE = (
    ("sparse_transformer", "_ModelConfig"),
    ("mesh_transformer", "_get_adjacency_matrix"),
    ("points_mesh_gnn", "_broadcast_batch_dim"),
    ("points_mesh_gnn", "_get_static_lat_lon_removing_trailing_padding"),
)

_PLAN_VERSION = 1

_TILE_KEYS = 32

_MASKED = -1e30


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

    Note
    ----
    Paths are counted in int8 to save memory, which is exact for nodes with
    fewer than 128 neighbours.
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
        new = step - step.multiply(current + previous)
        new.eliminate_zeros()
        previous, current = current, new
        shells.append(new)
    return shells


def _reach_by_block(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    order: np.ndarray,
    queries: int,
    n_columns: int,
) -> Iterator[np.ndarray]:
    """Attention mask of one block of queries after the other.

    Yields, for every block of ``queries`` consecutive nodes of ``order``,
    the boolean [queries, n_columns] matrix of the nodes (in the same
    order) that each query of the block may attend to. The array is reused
    from block to block; rows of queries beyond the last node are False.
    """
    shells = distance_shells(scipy.sparse.csr_matrix(adjacency)[order][:, order], k_hop)
    reach: np.ndarray = np.zeros((queries, n_columns), dtype=bool)
    for start in range(0, len(order), queries):
        reach[:] = False
        for shell in shells:
            rows = shell[start : start + queries]
            reach[
                np.repeat(np.arange(rows.shape[0]), np.diff(rows.indptr)), rows.indices
            ] = True
        yield reach


def _stack_ragged(rows: Sequence[np.ndarray], dtype: Any) -> np.ndarray:
    """Stack arrays that differ in their first axis, filled up with zeros."""
    longest = max(len(row) for row in rows)
    stacked: np.ndarray = np.zeros((len(rows), longest, *rows[0].shape[1:]), dtype)
    for i, row in enumerate(rows):
        stacked[i, : len(row)] = row
    return stacked


def block_attention_plan(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    queries: int,
) -> dict[str, np.ndarray]:
    """Static gather plan of :class:`BlockSparseAttention`.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim], used to form compact blocks
    queries : int
        Number of query nodes per block

    Returns
    -------
    dict[str, np.ndarray]
        ``order`` [n] node permutation and ``inverse`` [n] its inverse;
        ``keys`` [n_blocks, n_keys] the keys (in permuted numbering) that the
        queries of each block may attend to, padded with key 0; ``mask_bits``
        the [n_blocks, queries, n_keys] mask, packed along the key axis
    """
    order = compact_blocks(positions, queries)
    key_lists, masks = [], []
    for reach in _reach_by_block(adjacency, k_hop, order, queries, len(order)):
        key_list = np.flatnonzero(reach.any(axis=0))
        key_lists.append(key_list)
        masks.append(reach[:, key_list].T)

    allowed = _stack_ragged(masks, bool).transpose(0, 2, 1)
    allowed[~allowed.any(axis=-1), 0] = True
    return {
        "order": order,
        "inverse": np.argsort(order),
        "keys": _stack_ragged(key_lists, np.int32),
        "mask_bits": np.packbits(allowed, axis=-1),
    }


def tile_attention_plan(
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    queries: int,
) -> dict[str, np.ndarray]:
    """Static plan of :class:`FusedTileAttention`.

    Queries form tiles of ``queries`` nodes and keys form tiles of 32
    nodes; each query tile lists the key tiles that hold a key any of its
    queries may attend to.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim], used to form compact tiles
    queries : int
        Number of query nodes per tile

    Returns
    -------
    dict[str, np.ndarray]
        ``order`` [n] node permutation and ``inverse`` [n] its inverse;
        ``tiles`` [n_tiles, n_listed] the key tiles of each query tile and
        ``counts`` [n_tiles, 1] how many of them are in use; ``mask_words``
        [n_tiles, n_listed, queries] whose bit j says whether the query
        may attend to key j of the key tile
    """
    order = compact_blocks(positions, queries)
    n_key_tiles = -(-len(order) // _TILE_KEYS)
    lists, words = [], []
    for reach in _reach_by_block(
        adjacency, k_hop, order, queries, n_key_tiles * _TILE_KEYS
    ):
        by_tile = reach.reshape(queries, n_key_tiles, _TILE_KEYS)
        listed = np.flatnonzero(by_tile.any(axis=(0, 2)))
        packed = np.packbits(by_tile[:, listed], axis=-1, bitorder="little")
        lists.append(listed)
        words.append(np.ascontiguousarray(packed).view("<u4")[..., 0].T)

    mask_words = _stack_ragged(words, np.uint32)
    mask_words[:, 0][~mask_words.any(axis=1)] = 1
    return {
        "order": order,
        "inverse": np.argsort(order),
        "tiles": _stack_ragged(lists, np.int32),
        "counts": np.asarray([[len(listed)] for listed in lists], dtype=np.int32),
        "mask_words": mask_words,
    }


def cached_plan(
    build: Callable[..., dict[str, np.ndarray]],
    adjacency: "scipy.sparse.spmatrix",
    k_hop: int,
    positions: np.ndarray,
    queries: int,
    cache_dir: str | None = None,
) -> dict[str, np.ndarray]:
    """Build an attention plan, or load it from ``cache_dir``.

    A plan depends only on the mesh and the two settings. Building one for the
    0.25 degree mesh takes several seconds, loading it a fraction of one.

    Parameters
    ----------
    build : Callable[..., dict[str, np.ndarray]]
        :func:`block_attention_plan` or :func:`tile_attention_plan`
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency
    k_hop : int
        A query may attend to keys within this many edges, itself included
    positions : np.ndarray
        Node coordinates, shape [n, dim]
    queries : int
        Number of query nodes per block
    cache_dir : str | None, optional
        Directory for stored plans, by default None, which builds the plan
        without reading or writing a file

    Returns
    -------
    dict[str, np.ndarray]
        The plan, see ``build``
    """
    if cache_dir is None:
        return build(adjacency, k_hop, positions, queries)
    edges = scipy.sparse.csr_matrix(adjacency)
    edges.sort_indices()
    digest = hashlib.sha256(build.__name__.encode())
    for part in (
        np.asarray([_PLAN_VERSION, k_hop, queries, *edges.shape]),
        edges.indptr,
        edges.indices,
        np.ascontiguousarray(positions, dtype=np.float64),
    ):
        digest.update(np.ascontiguousarray(part).tobytes())
    path = os.path.join(cache_dir, f"{build.__name__}_{digest.hexdigest()[:24]}.npz")
    if os.path.exists(path):
        try:
            with np.load(path) as stored:
                return {name: stored[name] for name in stored.files}
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
            logger.debug(f"Rebuilding the attention plan, {path} is unusable: {error}")
    logger.debug(f"Building the attention plan of {edges.shape[0]} mesh nodes")
    plan = build(adjacency, k_hop, positions, queries)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        temporary = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(temporary, **plan)  # type: ignore[arg-type]
        os.replace(temporary, path)
    except OSError as error:
        logger.debug(f"Could not store the attention plan in {cache_dir}: {error}")
    return plan


def _pad_nodes(x: "jax.Array", multiple: int) -> "jax.Array":
    """Pad the node axis of [batch, node, ...] to a multiple of ``multiple``."""
    return jnp.pad(x, ((0, 0), (0, -x.shape[1] % multiple)) + ((0, 0),) * (x.ndim - 2))


class MeshAttention(abc.ABC):
    """Masked attention among mesh nodes, evaluated on blocks of queries.

    The base class of the two implementations. An instance holds the static
    plan of one mesh and maps scaled queries, keys and values to the
    attention output. It expects the nodes in the plan's order: apply
    :attr:`order` before the first layer and :attr:`inverse` after the last.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency with self edges
    k_hop : int
        A query may attend to keys within this many edges
    positions : np.ndarray
        Node coordinates [n, dim], used to form compact blocks
    queries : int
        Query nodes per block
    cache_dir : str | None, optional
        Directory to keep the plan in between runs, by default None
    """

    build_plan: Callable[..., dict[str, np.ndarray]]

    def __init__(
        self,
        adjacency: "scipy.sparse.spmatrix",
        k_hop: int,
        positions: np.ndarray,
        queries: int,
        cache_dir: str | None = None,
    ):
        self.queries = queries
        self.plan = cached_plan(
            type(self).build_plan, adjacency, k_hop, positions, queries, cache_dir
        )

    @property
    def order(self) -> np.ndarray:
        """Permutation that brings the nodes into the plan's order."""
        return self.plan["order"]

    @property
    def inverse(self) -> np.ndarray:
        """Permutation that restores the original node order."""
        return self.plan["inverse"]

    @abc.abstractmethod
    def __call__(self, q: "jax.Array", k: "jax.Array", v: "jax.Array") -> "jax.Array":
        """Attention output of every query.

        Parameters
        ----------
        q : jax.Array
            Queries [batch, n, heads, key_size], already scaled, plan order
        k : jax.Array
            Keys [batch, n, heads, key_size]
        v : jax.Array
            Values [batch, n, heads, value_size]

        Returns
        -------
        jax.Array
            [batch, n, heads, value_size]
        """


class BlockSparseAttention(MeshAttention):
    """Each block of queries is scored against the keys its mask touches.

    Equal to upstream's ``mha`` with the same mask. The scores of a block are
    one dense [queries, keys] matrix per head, about a tenth of what the GPU
    fallback ``triblockdiag_mha`` stores. Plain JAX: runs on any device.
    """

    build_plan = staticmethod(block_attention_plan)

    def __call__(self, q: "jax.Array", k: "jax.Array", v: "jax.Array") -> "jax.Array":
        batch, n, heads, _ = q.shape
        q = _pad_nodes(q, self.queries)
        q = q.reshape(batch, -1, self.queries, *q.shape[2:])
        keys = jnp.asarray(self.plan["keys"])
        allowed = jnp.unpackbits(
            jnp.asarray(self.plan["mask_bits"]), axis=-1, count=keys.shape[1]
        ).astype(bool)

        scores = jnp.einsum("bnqhd,bnkhd->bnhqk", q, k[:, keys])
        scores = jnp.where(allowed[None, :, None], scores, _MASKED)
        weights = transformer_utils.wrap_fn_for_upcast_downcast(scores, jax.nn.softmax)
        out = jnp.einsum("bnhqk,bnkhd->bnqhd", weights, v[:, keys])
        return out.reshape(batch, -1, heads, v.shape[-1])[:, :n]


class FusedTileAttention(MeshAttention):
    """Scores, softmax and weighted sum in one GPU kernel, tile by tile.

    Uses Pallas with the Triton backend on NVIDIA Ampere or newer GPUs.
    The compiled kernel requires power-of-two query tiles and per-head sizes.

    Parameters
    ----------
    adjacency : scipy.sparse.spmatrix
        Symmetric [n, n] mesh adjacency with self edges
    k_hop : int
        A query may attend to keys within this many edges
    positions : np.ndarray
        Node coordinates [n, dim], used to form compact tiles
    queries : int, optional
        Query nodes per tile, by default 64
    cache_dir : str | None, optional
        Directory to keep the plan in between runs, by default None
    products : KernelProducts, optional
        Arithmetic of the kernel's two matrix products, which all accumulate
        in float32. "float16" (default): factors rounded to float16; the
        fastest, because the kernel is limited by the bytes it reads. "tf32":
        float32 factors on tensor cores, as XLA multiplies float32 matrices
        on a GPU (exact float32 where the kernel is evaluated with plain JAX).
    warps : int, optional
        Triton's number of warps (32 threads each) per GPU block, by default 4
    stages : int, optional
        Triton's software pipeline depth, by default 1. Two stages need more
        shared memory than a block has with tiles of 64 queries.
    interpret : bool | None, optional
        Evaluate the kernel with plain JAX instead of compiling it for the
        GPU. By default None, which does so when JAX's default device is not
        a GPU; arrays committed to another device need an explicit value.
    """

    build_plan = staticmethod(tile_attention_plan)

    def __init__(
        self,
        adjacency: "scipy.sparse.spmatrix",
        k_hop: int,
        positions: np.ndarray,
        queries: int = 64,
        cache_dir: str | None = None,
        products: KernelProducts = "float16",
        warps: int = 4,
        stages: int = 1,
        interpret: bool | None = None,
    ):
        super().__init__(adjacency, k_hop, positions, queries, cache_dir)
        if products not in get_args(KernelProducts):
            raise ValueError(f"Unknown arithmetic of the products: {products!r}")
        self._factor = "float16" if products == "float16" else "float32"
        self.warps = warps
        self.stages = stages
        self.interpret = interpret

    def __call__(self, q: "jax.Array", k: "jax.Array", v: "jax.Array") -> "jax.Array":
        batch, n, heads, _ = q.shape

        q = _pad_nodes(q, self.queries)
        q = q.reshape(batch, -1, self.queries, heads, q.shape[-1])
        q = jnp.transpose(q, (1, 0, 3, 2, 4))
        q = q.reshape(q.shape[0], batch * heads, self.queries, q.shape[-1])

        def by_head(x: "jax.Array") -> "jax.Array":
            x = _pad_nodes(x, _TILE_KEYS)
            return jnp.transpose(x, (0, 2, 1, 3)).reshape(-1, x.shape[1], x.shape[3])

        dtype = q.dtype
        k, v = by_head(k), by_head(v)
        q, k, v = (x.astype(self._factor) for x in (q, k, v))
        out = self._kernel(q, k, v, dtype)
        out = out.reshape(-1, batch, heads, self.queries, out.shape[-1])
        out = jnp.transpose(out, (1, 0, 3, 2, 4))
        return out.reshape(batch, -1, heads, out.shape[-1])[:, :n]

    def _kernel(
        self, q: "jax.Array", k: "jax.Array", v: "jax.Array", dtype: Any
    ) -> "jax.Array":
        """Run the kernel.

        ``q`` is [n_tiles, heads, tile, key_size], ``k`` and ``v`` are
        [heads, n_keys, size] with n_keys a multiple of 32, all in the type
        of the factors; the result is [n_tiles, heads, tile, value_size] in
        ``dtype``.
        """
        try:
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import triton as plgpu
        except ImportError as error:
            raise ImportError(
                "The fused attention kernel needs jax.experimental.pallas with its "
                "Triton backend. Use the block-sparse attention instead, for "
                "WeatherNext 2 models with fast=FastSettings(attention_kernel=False)."
            ) from error

        interpret = self.interpret
        if interpret is None:
            interpret = jax.devices()[0].platform != "gpu"
        n_tiles, n_heads, tile, key_size = q.shape
        value_size = v.shape[-1]
        if not interpret and any(n & (n - 1) for n in (tile, key_size, value_size)):
            raise ValueError(
                "The compiled kernel needs powers of two for the queries per tile "
                f"and the sizes per head, got {tile}, {key_size} and {value_size}."
            )
        n_listed = self.plan["tiles"].shape[1]
        factor = jnp.dtype(self._factor)
        precision = lax.Precision.HIGH

        def kernel(
            q_ref: Any,
            k_ref: Any,
            v_ref: Any,
            tiles_ref: Any,
            words_ref: Any,
            count_ref: Any,
            out_ref: Any,
        ) -> None:
            q_tile = q_ref[...]
            bits = jnp.arange(_TILE_KEYS, dtype=jnp.uint32)[None, :]

            def one_key_tile(
                i: "jax.Array", carry: tuple["jax.Array", "jax.Array", "jax.Array"]
            ) -> tuple["jax.Array", "jax.Array", "jax.Array"]:
                top, total, acc = carry
                start = tiles_ref[i] * _TILE_KEYS
                k_tile = k_ref[pl.ds(start, _TILE_KEYS), :]
                v_tile = v_ref[pl.ds(start, _TILE_KEYS), :]
                scores = plgpu.dot(q_tile, k_tile, trans_b=True, precision=precision)
                allowed = ((words_ref[i, :][:, None] >> bits) & 1) != 0
                scores = jnp.where(allowed, scores, _MASKED)
                new_top = jnp.maximum(top, scores.max(axis=1))
                decay = jnp.exp(top - new_top)
                weights = jnp.exp(scores - new_top[:, None])
                total = total * decay + weights.sum(axis=1)
                acc = acc * decay[:, None] + plgpu.dot(
                    weights.astype(factor), v_tile, precision=precision
                )
                return new_top, total, acc

            init = (
                jnp.full((tile,), -jnp.inf, jnp.float32),
                jnp.zeros((tile,), jnp.float32),
                jnp.zeros((tile, value_size), jnp.float32),
            )
            _, total, acc = lax.fori_loop(0, count_ref[0], one_key_tile, init)
            out_ref[...] = (acc / total[:, None]).astype(out_ref.dtype)

        return pl.pallas_call(
            kernel,
            grid=(n_tiles, n_heads),
            in_specs=[
                pl.BlockSpec((None, None, tile, key_size), lambda g, h: (g, h, 0, 0)),
                pl.BlockSpec((None, k.shape[1], key_size), lambda g, h: (h, 0, 0)),
                pl.BlockSpec((None, v.shape[1], value_size), lambda g, h: (h, 0, 0)),
                pl.BlockSpec((None, n_listed), lambda g, h: (g, 0)),
                pl.BlockSpec((None, n_listed, tile), lambda g, h: (g, 0, 0)),
                pl.BlockSpec((None, 1), lambda g, h: (g, 0)),
            ],
            out_specs=pl.BlockSpec(
                (None, None, tile, value_size), lambda g, h: (g, h, 0, 0)
            ),
            out_shape=jax.ShapeDtypeStruct((n_tiles, n_heads, tile, value_size), dtype),
            compiler_params=plgpu.CompilerParams(
                num_warps=self.warps, num_stages=self.stages
            ),
            interpret=interpret,
            name="weathernext2_tile_attention",
        )(
            q,
            k,
            v,
            jnp.asarray(self.plan["tiles"]),
            jnp.asarray(self.plan["mask_words"]),
            jnp.asarray(self.plan["counts"]),
        )


def mesh_positions(mesh: Any) -> np.ndarray:
    """Cartesian coordinates [n, 3] of the nodes of upstream's mesh data."""
    return np.stack(
        feature_utils.lat_lon_to_cartesian(
            np.asarray(mesh.lat).reshape(-1), np.asarray(mesh.lon).reshape(-1)
        ),
        axis=-1,
    )


def _main_features(global_data: Any, *data: Any) -> tuple[Any, ...]:
    """Main features of each modality, followed by the global norm conditioning.

    The fast modules cover what WeatherNext 2 uses: no spatial norm
    conditioning and no global main inputs.
    """
    features = []
    for modality in data:
        main, norm_conditioning, _ = update_blocks.separate_combined_arrays(modality)
        if norm_conditioning is not None:
            raise NotImplementedError("Spatial norm conditioning is not supported.")
        features.append(main)
    global_norm_conditioning = None
    if global_data is not None:
        global_main, global_norm_conditioning, _ = (
            update_blocks.separate_combined_arrays(global_data)
        )
        if global_main is not None:
            raise NotImplementedError("Global main inputs are not supported.")
    return (*features, global_norm_conditioning)


def sparse_mha(x: "jax.Array", cfg: Any, attention: MeshAttention) -> "jax.Array":
    """Masked multi-head self-attention with one of the fast implementations.

    The function of upstream's ``sparse_transformer.mha`` with the mask the
    attention was planned for, with the same parameter names.

    Parameters
    ----------
    x : jax.Array
        Node features [batch, n, features], in the attention's node order
    cfg : Any
        Upstream transformer configuration
    attention : MeshAttention
        The attention implementation

    Returns
    -------
    jax.Array
        Attention output [batch, n, d_model]
    """
    q, k, v = (sparse_transformer.multihead_linear(x, name, cfg) for name in "qkv")
    out = attention(q * cfg.key_size**-0.5, k, v)
    out = out.reshape(*out.shape[:2], cfg.num_heads * cfg.value_size)
    w_init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
    return hk.Linear(cfg.d_model, name="mha_final", w_init=w_init)(out)


@check_optional_dependencies()
class FastBlock(_Block):  # type: ignore[misc,valid-type]
    """Upstream's transformer block with a fast attention.

    Mirrors ``sparse_transformer.Block.__call__``, which selects its attention
    by name and offers no way to add one. Upstream's constructor is skipped:
    it takes the mask of upstream's attention kernels, which is not built here.
    """

    def __init__(self, cfg: Any, attention: MeshAttention, name: str):
        hk.Module.__init__(self, name=name)
        self._cfg = cfg
        self._attention = attention

    def __call__(
        self, x: "jax.Array", global_norm_conditioning: "jax.Array"
    ) -> "jax.Array":
        def conditioned_norm(y: "jax.Array") -> "jax.Array":
            y = sparse_transformer.layernorm(y, create_scale=False, create_offset=False)
            return dense.LinearNormConditioning(name=self.name + "_norm_conditioning")(
                y, norm_conditioning=jnp.expand_dims(global_norm_conditioning, 1)
            )

        x = x + sparse_mha(conditioned_norm(x), self._cfg, self._attention)
        x = x + sparse_transformer.ffw(conditioned_norm(x), self._cfg)
        return x


@check_optional_dependencies()
class FastTransformer(_Transformer):  # type: ignore[misc,valid-type]
    """Upstream's mesh transformer with a fast attention.

    Upstream's constructor is skipped: it raises the adjacency to the power
    of ``attention_k_hop`` for the mask of its own attention kernels, which
    takes most of the model's start-up time and is not needed here.

    Parameters
    ----------
    adj_mat : scipy.sparse.csr_matrix
        Mesh adjacency with self edges, [n, n]
    positions : np.ndarray
        Node coordinates [n, 3], used to form compact blocks
    attention_k_hop : int
        Attention reaches nodes within this many mesh edges
    attention : Callable[..., MeshAttention]
        Called as ``attention(adj_mat, attention_k_hop, positions)``, for
        example ``functools.partial(BlockSparseAttention, queries=512)``
    name : str, optional
        Module name; the default matches upstream's so that checkpoints load
    **kwargs
        Remaining upstream transformer settings (sizes, initialisers); the
        settings of upstream's attention kernels among them are not used
    """

    def __init__(
        self,
        adj_mat: "scipy.sparse.csr_matrix",
        positions: np.ndarray,
        attention_k_hop: int,
        attention: Callable[..., MeshAttention],
        name: str = "transformer",
        **kwargs: Any,
    ):
        hk.Module.__init__(self, name=name)
        kwargs.pop("attention_type", None)
        self._attention = attention(adj_mat, attention_k_hop, positions)
        self._cfg = sparse_transformer._ModelConfig(
            mask_block_size=self._attention.queries, attention_type="mha", **kwargs
        )

    def __call__(
        self, node_features: "jax.Array", global_norm_conditioning: "jax.Array"
    ) -> "jax.Array":
        x = node_features[:, jnp.asarray(self._attention.order)]
        for i_layer in range(self._cfg.num_layers):
            x = FastBlock(self._cfg, self._attention, name=f"block_{i_layer:02d}")(
                x, global_norm_conditioning=global_norm_conditioning
            )
        x = dense.LinearNormConditioning(name=self.name + "_final_norm_conditioning")(
            sparse_transformer.layernorm(x, create_scale=False, create_offset=False),
            norm_conditioning=jnp.expand_dims(global_norm_conditioning, 1),
        )
        return x[:, jnp.asarray(self._attention.inverse)]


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
    attention : Callable[..., MeshAttention]
        Attention implementation, see :class:`FastTransformer`
    """

    def __init__(
        self,
        *,
        name: str,
        mesh_name: str = "mesh",
        transformer_kwargs: Any,
        attention: Callable[..., MeshAttention],
    ):
        super().__init__(
            name=name, mesh_name=mesh_name, transformer_kwargs=transformer_kwargs
        )
        self._attention = attention

    def __call__(
        self,
        triangular_mesh_data: Any,
        global_data: Any = None,
        is_training: bool | None = None,
    ) -> Any:
        features, global_norm_conditioning = _main_features(
            global_data, triangular_mesh_data
        )
        if features.ndim != 3:
            raise ValueError(f"Expected mesh features of rank 3, got {features.ndim}.")

        transformer = FastTransformer(
            adj_mat=mesh_transformer._get_adjacency_matrix(
                triangular_mesh_data=triangular_mesh_data, add_self_edges=True
            ),
            positions=mesh_positions(triangular_mesh_data),
            attention=self._attention,
            **self._transformer_kwargs,
        )
        outputs = transformer(
            jnp.transpose(features, axes=[1, 0, 2]),
            global_norm_conditioning=global_norm_conditioning,
        )
        return update_blocks.update_main_data(
            triangular_mesh_data, jnp.transpose(outputs, axes=[1, 0, 2])
        )


class _Edges(NamedTuple):
    """Edges between grid points and mesh nodes, sorted by receiver."""

    senders: np.ndarray
    receivers: np.ndarray
    raw: np.ndarray
    names: np.ndarray


def _scan_blocks(
    fn: Callable[..., "jax.Array"], arrays: Sequence[Any], block: int
) -> "jax.Array":
    """Apply ``fn`` to consecutive blocks of rows, one after the other.

    ``arrays`` share their leading axis. ``fn`` receives ``block`` rows of
    each (the last block is filled up with zeros) and returns one row per
    input row. Runs as a scan, so that ``fn`` is compiled once and only one
    block is in memory at a time.
    """
    n = arrays[0].shape[0]
    if n <= block:
        return fn(*arrays)
    n_blocks = -(-n // block)

    def split(array: Any) -> Any:
        pad = np.pad if isinstance(array, np.ndarray) else jnp.pad
        array = pad(array, ((0, n_blocks * block - n),) + ((0, 0),) * (array.ndim - 1))
        return array.reshape(n_blocks, block, *array.shape[1:])

    _, rows = hk.scan(
        lambda _, blocks: (None, fn(*blocks)),
        None,
        tuple(jnp.asarray(split(array)) for array in arrays),
    )
    return rows.reshape(-1, *rows.shape[2:])[:n]


@check_optional_dependencies()
class BlockedPointsMeshGNN(_PointsMeshGNN):  # type: ignore[misc,valid-type]
    """Upstream's graph network between grid points and mesh, in blocks.

    Evaluates one message-passing step in sender and receiver blocks using
    upstream sub-modules. Uniform receiver degrees use a scan; others use a loop.
    Stacked inputs, multiple steps, and graphs fitting one block use upstream.
    Spatial norm conditioning and global main inputs are unsupported.

    Parameters
    ----------
    receiver_block : int
        Receiving nodes per block (decoder: grid points, encoder: mesh nodes)
    sender_block : int
        Sending nodes per block (decoder: mesh nodes, encoder: grid points)
    **kwargs
        Arguments of upstream's ``PointsMeshTypedGraphGNN``
    """

    @_named_like_call
    def __init__(self, *, receiver_block: int, sender_block: int, **kwargs: Any):
        super().__init__(**kwargs)
        self._receiver_block = receiver_block
        self._sender_block = sender_block

    def _by_direction(self, points: Any, mesh: Any) -> tuple[Any, Any]:
        """The sending and the receiving one of the two node sets."""
        return (points, mesh) if self._is_points_to_mesh else (mesh, points)

    def __call__(
        self,
        triangular_mesh_data: Any,
        lat_lon_points_data: Any,
        global_data: Any = None,
        is_training: bool = False,
    ) -> tuple[Any, Any]:
        mesh, points, conditioning = _main_features(
            global_data, triangular_mesh_data, lat_lon_points_data
        )
        senders, receivers = self._by_direction(points, mesh)
        edges = None
        if (
            not self._stacked_points_inputs
            and self._deep_gnn_kwargs.get("num_message_passing_steps") == 1
            and self._deep_gnn_kwargs.get("num_processor_repetitions", 1) == 1
            and (
                receivers.shape[0] > self._receiver_block
                or senders.shape[0] > self._sender_block
            )
        ):
            edges = self._edges(triangular_mesh_data, lat_lon_points_data, mesh.dtype)
        if edges is None:
            return super().__call__(
                triangular_mesh_data, lat_lon_points_data, global_data, is_training
            )

        batch_size = max(
            triangular_mesh_data.point_dims_shape[1],
            lat_lon_points_data.point_dims_shape[1],
        )
        senders, receivers = (
            points_mesh_gnn._broadcast_batch_dim(features, batch_size, np_=jnp)
            for features in (senders, receivers)
        )
        update = functools.partial(
            self._update,
            names=edges.names,
            batch_size=batch_size,
            conditioning=conditioning,
        )
        new_receivers = self._update_receivers(update, senders, receivers, edges)
        one: np.ndarray = np.zeros(1, dtype=np.int32)
        new_senders = _scan_blocks(
            lambda rows: update(rows, receivers[:1], edges.raw[:1], one, one)[0],
            (senders,),
            self._sender_block,
        )

        new_points, new_mesh = self._by_direction(new_senders, new_receivers)
        return (
            update_blocks.update_main_data(triangular_mesh_data, new_mesh),
            update_blocks.update_main_data(lat_lon_points_data, new_points),
        )

    def _update_receivers(
        self,
        update: Callable[..., tuple["jax.Array", "jax.Array"]],
        senders: "jax.Array",
        receivers: "jax.Array",
        edges: _Edges,
    ) -> "jax.Array":
        """Update all receivers, one block of them with its edges after the other."""
        n_senders, n_receivers = senders.shape[0], receivers.shape[0]
        block = min(self._receiver_block, n_receivers)

        def update_block(
            rows: "jax.Array", edge_senders: Any, raw: Any, edge_receivers: Any
        ) -> "jax.Array":
            sender_rows = senders
            if n_senders > raw.shape[0]:
                sender_rows = senders[edge_senders]
                edge_senders = np.arange(raw.shape[0])
            return update(sender_rows, rows, raw, edge_senders, edge_receivers)[1]

        degree = np.bincount(edges.receivers, minlength=n_receivers)
        if degree.min() == degree.max():
            k = int(degree[0])
            block_receivers: np.ndarray = np.repeat(np.arange(block), k)
            return _scan_blocks(
                lambda rows, edge_senders, raw: update_block(
                    rows,
                    edge_senders.reshape(-1),
                    raw.reshape(-1, *raw.shape[2:]),
                    block_receivers,
                ),
                (
                    receivers,
                    edges.senders.reshape(n_receivers, k),
                    edges.raw.reshape(n_receivers, k, *edges.raw.shape[1:]),
                ),
                block,
            )
        starts = np.arange(0, n_receivers, block)
        bounds: np.ndarray = np.asarray(
            np.searchsorted(edges.receivers, np.append(starts, n_receivers))
        )
        return jnp.concatenate(
            [
                update_block(
                    receivers[start : start + block],
                    edges.senders[first:last],
                    edges.raw[first:last],
                    edges.receivers[first:last] - start,
                )
                for start, first, last in zip(starts, bounds[:-1], bounds[1:])
            ]
        )

    def _update(
        self,
        sender_rows: "jax.Array",
        receiver_rows: "jax.Array",
        raw: Any,
        edge_senders: Any,
        edge_receivers: Any,
        *,
        names: np.ndarray,
        batch_size: int,
        conditioning: Any,
    ) -> tuple["jax.Array", "jax.Array"]:
        """Upstream's network on a small graph.

        Parameters
        ----------
        sender_rows : jax.Array
            Features of the sending nodes [n_senders, batch, features]
        receiver_rows : jax.Array
            Features of the receiving nodes [n_receivers, batch, features]
        raw : Any
            Spatial features of the edges [n_edges, 1, n_features]
        edge_senders : Any
            Row of ``sender_rows`` that each edge comes from
        edge_receivers : Any
            Row of ``receiver_rows`` that each edge goes to, ascending and
            known when the function is compiled
        names : np.ndarray
            Names of the spatial edge features
        batch_size : int
            Size of the batch axis
        conditioning : Any
            Global norm conditioning [batch, features], or None

        Returns
        -------
        tuple[jax.Array, jax.Array]
            Updated sending and receiving nodes. The one that is not used
            costs nothing: the compiler drops what nothing reads.
        """
        node_sets = self._by_direction(
            points_mesh_gnn.POINT_NODES_NAME, points_mesh_gnn.MESH_NODES_NAME
        )
        edge_name = (
            "points_to_mesh_nodes"
            if self._is_points_to_mesh
            else "mesh_to_points_nodes"
        )
        spatial = xarray_jax.DataArray(
            jnp.moveaxis(jnp.asarray(raw), -1, 0),
            dims=("feature", "points", "batch"),
            coords={"feature": names},
        )
        encoded = points_mesh_gnn._broadcast_batch_dim(
            self._edge_encoder_dense(dict(spatial=spatial), conditioning),
            batch_size,
            np_=jnp,
        )
        graph = typed_graph.TypedGraph(
            context=typed_graph.Context(n_graph=np.array([1]), features=()),
            nodes={
                name: typed_graph.NodeSet(
                    n_node=np.array([rows.shape[0]]), features=rows
                )
                for name, rows in zip(node_sets, (sender_rows, receiver_rows))
            },
            edges={
                typed_graph.EdgeSetKey(edge_name, node_sets): typed_graph.EdgeSet(
                    n_edge=np.array([encoded.shape[0]]),
                    indices=typed_graph.EdgesIndices(
                        senders=edge_senders, receivers=edge_receivers
                    ),
                    features=encoded,
                )
            },
        )
        updated = self._typed_graph_gnn(
            graph, None if conditioning is None else conditioning[None]
        )
        return tuple(updated.nodes[name].features for name in node_sets)  # type: ignore[return-value]

    def _edges(self, mesh_data: Any, points_data: Any, dtype: Any) -> _Edges | None:
        """The graph exactly as upstream builds it.

        None if it has no edges or the data carry padding.
        """
        point_lat, point_lon = (
            points_mesh_gnn._get_static_lat_lon_removing_trailing_padding(points_data)
        )
        mesh_lat, mesh_lon = (
            points_mesh_gnn._get_static_lat_lon_removing_trailing_padding(mesh_data)
        )
        if (
            len(point_lat) != points_data.point_dims_shape[0]
            or len(mesh_lat) != mesh_data.point_dims_shape[0]
        ):
            return None
        point_index, mesh_index = self._get_edge_indices(
            point_lat, point_lon, mesh_lat, mesh_lon, mesh_data.finest_faces
        )
        if len(point_index) == 0:
            return None
        senders, receivers = self._by_direction(point_index, mesh_index)
        sender_data, receiver_data = self._by_direction(points_data, mesh_data)
        sorting = np.argsort(receivers)
        senders, receivers = senders[sorting], receivers[sorting]
        features = feature_utils.get_edge_features(
            sender_lat=sender_data.lat.squeeze(1),
            sender_lon=sender_data.lon.squeeze(1),
            receiver_lat=receiver_data.lat.squeeze(1),
            receiver_lon=receiver_data.lon.squeeze(1),
            sender_indices=senders,
            receiver_indices=receivers,
            **self._spatial_edge_features_kwargs,
        )
        raw = (
            xr.Dataset(
                {
                    name: xr.DataArray(value[:, None], dims=("points", "batch"))
                    for name, value in features.items()
                }
            )
            .astype(dtype)
            .to_dataarray(dim="feature")
        )
        return _Edges(
            senders=senders.astype(np.int32),
            receivers=receivers,
            raw=np.asarray(raw.transpose("points", "batch", "feature").values),
            names=raw.coords["feature"].values,
        )


def _swap_constructor(
    constructor: "functools.partial[Any]",
    upstream: type,
    replacement: type,
    **settings: Any,
) -> Callable[..., Any]:
    """Partial of ``replacement`` with the arguments of a partial of ``upstream``."""
    if getattr(constructor, "func", None) is not upstream:
        raise ValueError(f"Expected a partial of weathernext's {upstream.__name__}")
    return functools.partial(
        replacement, *constructor.args, **{**constructor.keywords, **settings}
    )


def use_fast_mesh_transformer(
    mesh_model_ctor: "functools.partial[Any]", attention: Callable[..., MeshAttention]
) -> Callable[..., Any]:
    """Swap upstream's mesh transformer constructor for the fast one.

    Parameters
    ----------
    mesh_model_ctor : functools.partial
        ``functools.partial`` of upstream's ``MeshSparseTransformer`` from the
        model configuration
    attention : Callable[..., MeshAttention]
        Attention implementation, called as ``attention(adjacency, k_hop,
        positions)``; for example ``functools.partial(BlockSparseAttention,
        queries=512)``

    Returns
    -------
    Callable[..., Any]
        Constructor of :class:`FastMeshSparseTransformer` with the same settings
    """
    return _swap_constructor(
        mesh_model_ctor,
        _MeshSparseTransformer,
        FastMeshSparseTransformer,
        attention=attention,
    )


def batched_points_mesh(constructor: Callable, *args: Any, **kwargs: Any) -> Any:
    """Omit XLA's sorted scatter hint for batched GPU receiver sums."""
    model = constructor(*args, **kwargs)
    gnn = model._typed_graph_gnn
    aggregation = gnn._aggregate_edges_for_nodes_constructor
    sharding = model._deep_gnn_kwargs.get("gather_scatter_kwargs") or {}

    def receivers(indices: Any, num_output_rows: int) -> Callable:
        # The original constructor validates the static receiver order.
        original = aggregation.receivers(indices, num_output_rows)

        def reduce_edges(edges: Any, *args: Any, **kwargs: Any) -> Any:
            if edges.shape[1] == 1:
                return original(edges, *args, **kwargs)
            reduce = gather_scatter_ops.create_static_segment_sum(
                indices, num_output_rows, **sharding
            )
            return reduce(edges, *args, **kwargs)

        return reduce_edges

    gnn._aggregate_edges_for_nodes_constructor = dataclasses.replace(
        aggregation, receivers=receivers
    )
    return model


def use_blocked_points_mesh(
    model_ctor: "functools.partial[Any]", receiver_block: int, sender_block: int
) -> Callable[..., Any]:
    """Swap upstream's points-mesh graph network constructor for the blocked one.

    Parameters
    ----------
    model_ctor : functools.partial
        ``functools.partial`` of upstream's ``PointsMeshTypedGraphGNN`` from the
        model configuration (encoder or decoder)
    receiver_block : int
        Receiving nodes per block (decoder: grid points, encoder: mesh nodes)
    sender_block : int
        Sending nodes per block

    Returns
    -------
    Callable[..., Any]
        Constructor of :class:`BlockedPointsMeshGNN` with the same settings
    """
    return _swap_constructor(
        model_ctor,
        _PointsMeshGNN,
        BlockedPointsMeshGNN,
        receiver_block=receiver_block,
        sender_block=sender_block,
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
