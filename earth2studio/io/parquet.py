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

from __future__ import annotations

import os
from collections.abc import Hashable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from earth2studio.utils.type import FrameSchema

try:
    import cudf
except ImportError:
    cudf = None  # type: ignore[assignment]


class ParquetBackend:
    """Store DataFrame streams as Parquet files, one per time and member.

    Rows are buffered until :meth:`flush`, then written to
    ``{root}/{time}.parquet``, or ``{root}/{time}_ens{member}.parquet`` for
    frames with an ``ensemble`` column, with times formatted as
    ``YYYYmmddTHHMMSS``. Each file is written whole and replaced atomically, so
    rewriting a key, as a rerun of an interrupted work item does, replaces it.
    Every file is stored with the schema's dtypes, string and object columns
    as Arrow strings, so files agree even where a column is all null. Ranks
    writing different keys never share a file. Read the store back with
    ``pd.read_parquet(root)``.

    Parameters
    ----------
    root : str | os.PathLike
        Directory holding the files, created if missing.

    Examples
    --------
    >>> output = {"tracks": ParquetBackend("out/tracks")}
    >>> Pipeline(runner, output=output).run(items)
    >>> tracks = pd.read_parquet("out/tracks")
    """

    write_blocks = {"time": 1, "ensemble": 1}
    """Every ``(time, ensemble)`` key has its own file."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)
        self.schema = pa.schema([])
        self._buffer: dict[tuple[Hashable, ...], list[pd.DataFrame]] = {}
        self._closed = False

    def add_frame(self, schema: FrameSchema) -> None:
        """Create the store directory and record the schema's columns and dtypes.

        Parameters
        ----------
        schema : FrameSchema
            Columns to store, including ``time`` and, for ensembles,
            ``ensemble``.

        Raises
        ------
        ValueError
            If ``schema`` has no ``time`` column.
        """
        if "time" not in schema:
            raise ValueError("ParquetBackend needs a 'time' column to key files")
        fields = []
        for name, values in schema.items():
            dtype = np.asarray(values).dtype
            if dtype.kind in "mM":  # Arrow takes s, ms, us and ns units only
                dtype = np.dtype(f"{dtype.str[:3]}[ns]")
            arrow = pa.string() if dtype.kind in "OU" else pa.from_numpy_dtype(dtype)
            fields.append((name, arrow))
        self.schema = pa.schema(fields)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, x: pd.DataFrame | cudf.DataFrame) -> None:
        """Buffer the rows of ``x`` until the next :meth:`flush`.

        Parameters
        ----------
        x : pd.DataFrame | cudf.DataFrame
            pandas or cuDF frame holding every schema column, cast to its stored
            dtype on :meth:`flush`; other columns are dropped. cuDF rows are
            copied to host memory. Empty frames write nothing.

        Raises
        ------
        RuntimeError
            If the backend is closed.
        ValueError
            If ``x`` lacks a schema column.
        """
        if self._closed:
            raise RuntimeError("ParquetBackend is closed")
        columns = self.schema.names
        missing = [name for name in columns if name not in x.columns]
        if missing:
            raise ValueError(f"Frame lacks columns {missing}")
        keys = [name for name in ("time", "ensemble") if name in columns]
        rows = x[columns]
        if cudf is not None and isinstance(rows, cudf.DataFrame):
            rows = rows.to_pandas()
        for key, group in rows.groupby(keys, sort=False):
            self._buffer.setdefault(key, []).append(group)

    def flush(self) -> None:
        """Write every buffered key to its file, replacing earlier contents."""
        for key, frames in self._buffer.items():
            name = pd.Timestamp(key[0]).strftime("%Y%m%dT%H%M%S")  # type: ignore[arg-type]
            if len(key) > 1:
                name += f"_ens{key[1]}"
            name += ".parquet"
            # Hidden while partial, so readers of the directory skip it.
            tmp = self.root / f".{name}.tmp"
            rows = pd.concat(frames, ignore_index=True)
            table = pa.Table.from_pandas(rows, self.schema, preserve_index=False)
            pq.write_table(table, tmp)
            os.replace(tmp, self.root / name)
        self._buffer.clear()

    def close(self) -> None:
        """Flush buffered rows; later writes raise. Idempotent."""
        if not self._closed:
            self.flush()
        self._closed = True
