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
    dense = mesh_transformer = sparse_transformer = update_blocks = None
    points_mesh_gnn = typed_graph = None
    feature_utils = transformer_utils = None
    _Block = _Transformer = _MeshSparseTransformer = _PointsMeshGNN = object


# Bump when the layout of the plan changes, so that stored plans are not reused.
_PLAN_VERSION = 2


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
    if cache_dir is None:
        return block_attention_plan(adjacency, k_hop, positions, block_size)
    edges = scipy.sparse.csr_matrix(adjacency)
    edges.sort_indices()
    digest = hashlib.sha256()
    for part in (
        np.asarray([_PLAN_VERSION, k_hop, block_size, *edges.shape]),
        edges.indptr,
        edges.indices,
        np.ascontiguousarray(positions, dtype=np.float64),
    ):
        digest.update(np.ascontiguousarray(part).tobytes())
    path = os.path.join(cache_dir, f"attention_plan_{digest.hexdigest()[:24]}.npz")
    names = ("order", "inverse", "keys", "mask_bits", "n_keys", "padding")
    if os.path.exists(path):
        try:
            with np.load(path) as stored:
                plan = {name: stored[name] for name in names}
            plan["n_keys"], plan["padding"] = int(plan["n_keys"]), int(plan["padding"])
            return plan
        except (OSError, KeyError, ValueError):
            pass  # unreadable or incomplete file: build the plan again
    plan = block_attention_plan(adjacency, k_hop, positions, block_size)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        # written under another name first, so that a reader never sees half a file
        temporary = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(temporary, **{name: plan[name] for name in names})
        os.replace(temporary, path)
    except OSError:
        pass  # the cache is an optimisation only
    return plan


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
    cache_dir : str | None, optional
        Directory to keep the attention plan in between runs, by default None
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
        name: str = "transformer",
        **kwargs: Any,
    ):
        hk.Module.__init__(self, name=name)
        kwargs.pop("attention_type", None)
        self._block_size = block_size
        self._plan = cached_block_attention_plan(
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
    cache_dir : str | None, optional
        Directory to keep the attention plan in between runs, by default None
    """

    def __init__(
        self,
        *,
        name: str,
        mesh_name: str = "mesh",
        transformer_kwargs: Mapping[str, Any],
        block_size: int = 256,
        cache_dir: str | None = None,
    ):
        super().__init__(
            name=name, mesh_name=mesh_name, transformer_kwargs=transformer_kwargs
        )
        self._block_size = block_size
        self._cache_dir = cache_dir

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
            cache_dir=self._cache_dir,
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
        },
    )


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
        local_receivers = np.repeat(np.arange(block), k)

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
