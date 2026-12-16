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

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from earth2studio.io import FrameIOBackend, IOBackend, ParquetBackend
from earth2studio.utils.type import FrameSchema

T0 = np.datetime64("2026-01-01T00", "ns")
T1 = np.datetime64("2026-01-02T00", "ns")


def _schema() -> FrameSchema:
    return FrameSchema(
        ensemble=np.empty(0, dtype=np.int64),
        time=np.empty(0, dtype="datetime64[ns]"),
        lead_time=np.empty(0, dtype="timedelta64[h]"),
        value=np.empty(0, dtype=np.float32),
        label=np.empty(0, dtype=str),
    )


def _frame(time: np.datetime64, members: list[int], value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "value": np.full(len(members), value, dtype=np.float32),
            "lead_time": np.timedelta64(6, "h").astype("timedelta64[ns]"),
            "time": time,
            "ensemble": members,
            "label": None if value == 1.0 else "storm",
            "extra": "dropped",
        }
    )


def test_conforms_to_the_frame_protocol_only() -> None:
    backend = ParquetBackend("unused")
    assert isinstance(backend, FrameIOBackend)
    assert not isinstance(backend, IOBackend)


def test_rows_are_written_per_time_and_member_on_flush(tmp_path: Path) -> None:
    backend = ParquetBackend(tmp_path / "tracks")
    backend.add_table(_schema())
    backend.write(_frame(T0, [0, 1], 1.0))
    backend.write(_frame(T0, [0], 2.0))
    backend.write(_frame(T1, [0], 3.0).iloc[:0])
    assert not list((tmp_path / "tracks").iterdir())

    backend.flush()
    files = sorted(p.name for p in (tmp_path / "tracks").iterdir())
    assert files == ["20260101T000000_ens0.parquet", "20260101T000000_ens1.parquet"]
    member0 = pd.read_parquet(tmp_path / "tracks" / files[0])
    assert list(member0.columns) == list(_schema())
    assert member0["value"].tolist() == [1.0, 2.0]
    assert member0["label"].tolist() == [None, "storm"]
    # Member 1's labels are all null, yet stored with the declared type.
    member1 = pq.read_schema(tmp_path / "tracks" / files[1])
    assert member1.field("label").type == pa.string()
    assert len(pd.read_parquet(tmp_path / "tracks")) == 3


def test_rewriting_a_key_replaces_its_file(tmp_path: Path) -> None:
    backend = ParquetBackend(tmp_path)
    backend.add_table(_schema())
    backend.write(_frame(T0, [0], 1.0))
    backend.flush()
    backend.write(_frame(T0, [0], 2.0))
    backend.close()
    assert pd.read_parquet(tmp_path)["value"].tolist() == [2.0]


def test_deterministic_files_are_keyed_by_time(tmp_path: Path) -> None:
    schema = _schema()
    del schema["ensemble"]
    backend = ParquetBackend(tmp_path)
    backend.add_table(schema)
    backend.write(_frame(T1, [0], 1.0))
    backend.close()
    assert [p.name for p in tmp_path.iterdir()] == ["20260102T000000.parquet"]


def test_schema_changes_raise(tmp_path: Path) -> None:
    backend = ParquetBackend(tmp_path)
    backend.add_table(_schema())
    backend.add_table(_schema())
    deterministic = _schema()
    del deterministic["ensemble"]
    with pytest.raises(ValueError, match="already stores"):
        backend.add_table(deterministic)
    backend.write(_frame(T0, [0], 1.0))
    backend.close()

    ParquetBackend(tmp_path).add_table(_schema())
    with pytest.raises(ValueError, match="differs from the files"):
        ParquetBackend(tmp_path).add_table(deterministic)


def test_missing_columns_and_closed_writes_raise(tmp_path: Path) -> None:
    backend = ParquetBackend(tmp_path)
    backend.add_table(_schema())
    with pytest.raises(ValueError, match="lacks columns"):
        backend.write(_frame(T0, [0], 1.0).drop(columns="value"))
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.write(_frame(T0, [0], 1.0))


def test_cudf_frames_are_stored(tmp_path: Path) -> None:
    cudf = pytest.importorskip("cudf")
    backend = ParquetBackend(tmp_path)
    backend.add_table(_schema())
    backend.write(cudf.from_pandas(_frame(T0, [0, 1], 2.0)))
    backend.close()
    assert pd.read_parquet(tmp_path)["value"].tolist() == [2.0, 2.0]
