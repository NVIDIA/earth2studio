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

"""Output-store lifecycle for :class:`earth2studio.run.pipeline.Pipeline`.

:class:`OutputManager` is internal: it owns one IO backend per stream and
drives their lifecycle (``prepare``, ``write``, ``flush``, ``close``). It is
rank-local and runs no collectives; ``Pipeline`` orders the ranks around it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger
from numpy.typing import ArrayLike

from earth2studio.io.base import FrameIOBackend, IOBackend
from earth2studio.io.utils import output_template
from earth2studio.run.work import WorkItem, _validate_items
from earth2studio.utils.type import CoordinateSystem, FrameSchema

if TYPE_CHECKING:
    import cudf

# Dimensions work is distributed over: an item writes one `time` and its
# `member_ids` along `ensemble`. Every other dimension is written whole by a
# single item, so no two ranks ever share one of its blocks.
_DISTRIBUTED_DIMS = ("time", "ensemble")


class OutputManager:
    """Per-stream output stores.

    One IO backend is held per stream name. Streams without a backend are not
    written, so a caller may hand over a partial mapping.

    Parameters
    ----------
    backends : Mapping[str, IOBackend | FrameIOBackend]
        Stream name to the backend its outputs are written to: a
        :class:`FrameIOBackend` for tabular streams, an :class:`IOBackend` for
        the rest.
    """

    def __init__(self, backends: Mapping[str, IOBackend | FrameIOBackend]) -> None:
        self.backends: dict[str, IOBackend | FrameIOBackend] = dict(backends)
        self._unscheduled: set[str] = set()
        self._closed = False

    def prepare(
        self,
        schemas: Mapping[str, CoordinateSystem | FrameSchema],
        items: Sequence[WorkItem],
    ) -> None:
        """Create or validate every store, spanning all work items.

        Each store's template comes from its stream's planning signature, the
        sorted unique item times and, for ensembles, the sorted union of
        ``member_ids`` over every item. The stores therefore span the whole
        campaign, so a resume at any world size reuses them (``X8``). A stream
        with no scheduled lead times, such as a diagnostic that starts at the
        first forecast when every item ends at lead time 0, gets no store. Adding
        arrays that already exist only validates them (``I4``), so ranks after
        the first one to prepare change nothing (``X13``). A tabular stream's
        store gets its schema with leading ``ensemble`` (for ensembles) and
        ``time`` columns.

        Parameters
        ----------
        schemas : Mapping[str, CoordinateSystem | FrameSchema]
            Planning signature per stream, as a runner's ``output_coords``
            gives them: ``lead_time``, ``variable`` and the grid's dimensions
            are fixed, ``time`` and ``ensemble`` are not. Tabular streams give
            a ``FrameSchema``.
        items : Sequence[WorkItem]
            Every item of the run, including the items already done.

        Raises
        ------
        ValueError
            If a backend names a stream without a schema or does not fit its
            stream's kind, or ``items`` is empty or repeats a
            ``(time, member)``.
        """
        unknown = sorted(set(self.backends).difference(schemas))
        if unknown:
            raise ValueError(f"Output backends name unknown streams: {unknown}")
        if self.backends and not items:
            raise ValueError("Output stores cannot be prepared without work items")
        _validate_items(items)

        times = np.unique(
            np.array([item.time for item in items], dtype="datetime64[ns]")
        )
        members = np.array(
            sorted({int(member) for item in items for member in item.member_ids}),
            dtype=np.int64,
        )
        leading: dict[str, ArrayLike] = {}
        if members.size:
            leading["ensemble"] = members
        leading["time"] = times

        for stream, backend in self.backends.items():
            schema = schemas[stream]
            if not isinstance(schema, xr.DataArray):
                if not isinstance(backend, FrameIOBackend):
                    raise ValueError(
                        f"Stream '{stream}' yields DataFrames, so its backend "
                        f"must be a FrameIOBackend, not {type(backend).__name__}"
                    )
                columns = FrameSchema()
                if members.size:
                    columns["ensemble"] = np.empty(0, dtype=np.int64)
                columns["time"] = np.empty(0, dtype="datetime64[ns]")
                columns.update(schema)
                backend.add_table(columns)
                continue
            if isinstance(backend, FrameIOBackend):
                raise ValueError(
                    f"Stream '{stream}' yields DataArrays, but its backend "
                    f"{type(backend).__name__} stores DataFrames"
                )
            if "lead_time" in schema.dims and schema.sizes["lead_time"] == 0:
                logger.info(f"Stream '{stream}' has no scheduled outputs; no store")
                self._unscheduled.add(stream)
                continue
            logger.debug(f"Adding arrays for stream '{stream}'")
            backend.add_array(output_template(schema, leading))

    def check_distributed(self) -> None:
        """Reject stores that ranks would share, after :meth:`prepare` (``X14``).

        Ranks write different ``time`` and ``ensemble`` positions, so a store
        is safe only with blocks of 1 along both. Backends report their stored
        layout through an optional ``write_blocks`` property; those without one
        cannot be checked and warn once per type (``X15``).

        Raises
        ------
        ValueError
            If a store has a block wider than 1 along ``time`` or ``ensemble``.
        """
        unchecked: set[str] = set()
        for stream, backend in self.backends.items():
            if stream in self._unscheduled:
                continue
            blocks = getattr(backend, "write_blocks", None)
            if blocks is None:
                unchecked.add(type(backend).__name__)
                continue
            wide = {
                dim: blocks[dim] for dim in _DISTRIBUTED_DIMS if blocks.get(dim, 1) > 1
            }
            if wide:
                raise ValueError(
                    f"Store of stream '{stream}' has blocks {wide}. Ranks write "
                    f"different {list(_DISTRIBUTED_DIMS)} positions, so blocks "
                    "along them must be 1, or ranks would overwrite each other's "
                    "data. Recreate the store chunked at 1 along them."
                )
        for name in sorted(unchecked):
            logger.warning(
                f"{name} reports no write_blocks, so it cannot be checked for "
                "distributed writes: a process-local backend holds only its own "
                "rank's items, and shared storage may be corrupted."
            )

    def write(
        self, stream: str, x: xr.DataArray | pd.DataFrame | cudf.DataFrame
    ) -> None:
        """Write one output, skipping streams without a backend.

        Parameters
        ----------
        stream : str
            Stream the output belongs to.
        x : xr.DataArray | pd.DataFrame | cudf.DataFrame
            Field to write, located in the store by its coordinate labels, or
            frame to write, keyed by its ``time`` and ``ensemble`` columns.
        """
        backend = self.backends.get(stream)
        if backend is None:
            return
        backend.write(x)  # type: ignore[arg-type]

    def flush(self) -> None:
        """Flush every backend, making earlier writes visible to readers (``I9``)."""
        for backend in self.backends.values():
            backend.flush()

    def close(self) -> Exception | None:
        """Close every backend, even after a failure. Idempotent.

        Closed backends are kept, so they stay readable for callers that
        return them (``I11``). A failure is returned rather than raised, so the
        caller can report it through the same failure-flag reduction as a run
        failure instead of leaving the other ranks waiting.

        Returns
        -------
        Exception | None
            The first error a backend's ``close`` raised, or ``None``. Always
            ``None`` on a repeated call.
        """
        if self._closed:
            return None
        self._closed = True
        errors: list[Exception] = []
        for stream, backend in self.backends.items():
            try:
                backend.close()
            except Exception as error:  # noqa: BLE001 - every backend must close
                logger.error(f"Closing the store of stream '{stream}' failed: {error}")
                errors.append(error)
        return errors[0] if errors else None
