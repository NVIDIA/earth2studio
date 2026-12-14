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
"""

import functools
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
    from weathernext.utils import (
        dense,
        mesh_transformer,
        sparse_transformer,
        update_blocks,
    )
    from weathernext.utils import model_utils as feature_utils
    from weathernext.utils import sparse_transformer_utils as transformer_utils

    _Block = sparse_transformer.Block
    _Transformer = sparse_transformer.Transformer
    _MeshSparseTransformer = mesh_transformer.MeshSparseTransformer
except ImportError:
    OptionalDependencyFailure("weathernext")
    hk = jax = jnp = scipy = None  # type: ignore[assignment]
    dense = mesh_transformer = sparse_transformer = update_blocks = None
    feature_utils = transformer_utils = None
    _Block = _Transformer = _MeshSparseTransformer = object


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
    q = q.reshape(q.shape[0], -1, block_size, *q.shape[2:])
    keys = jnp.asarray(plan["keys"])
    k = k[:, keys]  # [batch, n_blocks, n_keys, heads, key_size]
    v = v[:, keys]
    allowed = jnp.unpackbits(
        jnp.asarray(plan["mask_bits"]), axis=-1, count=plan["n_keys"]
    ).astype(bool)

    # scaling the queries instead of the logits saves a pass over the logits
    logits = jnp.einsum("bnqhd,bnkhd->bnhqk", q * cfg.key_size**-0.5, k)
    logits = jnp.where(allowed[None, :, None], logits, -1e30)
    weights = transformer_utils.wrap_fn_for_upcast_downcast(logits, jax.nn.softmax)
    out = jnp.einsum("bnhqk,bnkhd->bnqhd", weights, v)
    out = out.reshape(out.shape[0], -1, cfg.num_heads * cfg.value_size)[:, :n]

    w_init = hk.initializers.VarianceScaling(cfg.attn_winit_final_mult / cfg.num_layers)
    return hk.Linear(cfg.d_model, name="mha_final", w_init=w_init)(out)


class FastBlock(_Block):  # type: ignore[misc,valid-type]
    """Upstream transformer block with block-sparse attention."""

    def __init__(self, cfg: Any, plan: Mapping[str, Any], block_size: int, name: str):
        hk.Module.__init__(self, name=name)
        self._cfg = cfg
        self._plan = plan
        self._block_size = block_size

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
        x = x + block_sparse_mha(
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
        Query nodes per attention block, by default 256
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
        name: str = "transformer",
        **kwargs: Any,
    ):
        hk.Module.__init__(self, name=name)
        kwargs.pop("attention_type", None)
        self._block_size = block_size
        self._plan = block_attention_plan(
            adj_mat, attention_k_hop, positions, block_size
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
                self._cfg, self._plan, self._block_size, name="block_%02d" % i_layer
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
        Query nodes per attention block, by default 256
    """

    def __init__(
        self,
        *,
        name: str,
        mesh_name: str = "mesh",
        transformer_kwargs: Mapping[str, Any],
        block_size: int = 256,
    ):
        super().__init__(
            name=name, mesh_name=mesh_name, transformer_kwargs=transformer_kwargs
        )
        self._block_size = block_size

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
        transformer = FastTransformer(
            adj_mat=adj_mat,
            positions=positions,
            block_size=self._block_size,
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
    mesh_model_ctor: "functools.partial[Any]", block_size: int = 256
) -> Callable[..., Any]:
    """Swap upstream's mesh transformer constructor for the fast one.

    Parameters
    ----------
    mesh_model_ctor : functools.partial
        ``functools.partial`` of upstream's ``MeshSparseTransformer`` from the
        model configuration
    block_size : int, optional
        Query nodes per attention block, by default 256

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
        **{**mesh_model_ctor.keywords, "block_size": block_size},
    )
