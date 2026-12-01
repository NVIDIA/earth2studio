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

import os
from collections.abc import Hashable
from pathlib import Path

import pandas as pd

from earth2studio.utils.type import FrameSchema


class ParquetBackend:
    """Store DataFrame streams as Parquet files, one per time and member.

    Rows are buffered until :meth:`flush`, then written to
    ``{root}/{time}.parquet``, or ``{root}/{time}_ens{member}.parquet`` for
    frames with an ``ensemble`` column, with times formatted as
    ``YYYYmmddTHHMMSS``. Each file is written whole and replaced atomically, so
    rewriting a key, as a rerun of an interrupted work item does, replaces it.
    Ranks writing different keys never share a file. Read the store back with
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
        self.columns: list[str] = []
        self._buffer: dict[tuple[Hashable, ...], list[pd.DataFrame]] = {}
        self._closed = False

    def add_frame(self, schema: FrameSchema) -> None:
        """Create the store directory and record the schema's column order.

        Parameters
        ----------
        schema : FrameSchema
            Columns to store, including ``time`` and, for ensembles,
            ``ensemble``.
        """
        if "time" not in schema:
            raise ValueError("ParquetBackend needs a 'time' column to key files")
        self.columns = list(schema)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, x: pd.DataFrame) -> None:
        """Buffer the rows of ``x`` until the next :meth:`flush`.

        Parameters
        ----------
        x : pd.DataFrame
            Frame holding every schema column; other columns are dropped. Empty
            frames write nothing.

        Raises
        ------
        RuntimeError
            If the backend is closed.
        ValueError
            If ``x`` lacks a schema column.
        """
        if self._closed:
            raise RuntimeError("ParquetBackend is closed")
        missing = [name for name in self.columns if name not in x.columns]
        if missing:
            raise ValueError(f"Frame lacks columns {missing}")
        keys = [name for name in ("time", "ensemble") if name in self.columns]
        for key, rows in x[self.columns].groupby(keys, sort=False):
            self._buffer.setdefault(key, []).append(rows)

    def flush(self) -> None:
        """Write every buffered key to its file, replacing earlier contents."""
        for key, frames in self._buffer.items():
            name = _file_name(key)
            # Hidden while partial, so readers of the directory skip it.
            tmp = self.root / f".{name}.tmp"
            pd.concat(frames, ignore_index=True).to_parquet(tmp, index=False)
            os.replace(tmp, self.root / name)
        self._buffer.clear()

    def close(self) -> None:
        """Flush buffered rows; later writes raise. Idempotent."""
        if not self._closed:
            self.flush()
        self._closed = True


def _file_name(key: tuple[Hashable, ...]) -> str:
    """File name for a ``(time,)`` or ``(time, ensemble)`` key."""
    name = pd.Timestamp(key[0]).strftime("%Y%m%dT%H%M%S")  # type: ignore[arg-type]
    if len(key) > 1:
        name += f"_ens{key[1]}"
    return f"{name}.parquet"
