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

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import pandas as pd
import xarray as xr

from earth2studio.utils.type import FrameSchema

if TYPE_CHECKING:
    import cudf


# --8<-- [start:io-backend-interface]
@runtime_checkable
class IOBackend(Protocol):
    """Interface for a DataArray IO backend."""

    def add_array(self, template: xr.DataArray) -> None:
        """Create storage for the arrays a template describes.

        Parameters
        ----------
        template : xr.DataArray
            Concrete coordinate signature; field values are never read. Each
            ``variable`` label names one array over the remaining dimensions;
            without a ``variable`` dimension, the template's name does.
        """
        pass

    def write(self, x: xr.DataArray) -> None:
        """Write a field at the positions its coordinate labels identify.

        Parameters
        ----------
        x : xr.DataArray
            NumPy-, CuPy- or Torch-backed field holding a subset of the store's
            labels along each dimension. It is never modified.
        """
        pass

    def flush(self) -> None:
        """Block until every earlier write is visible to readers of the store."""
        pass

    def close(self) -> None:
        """Flush, finalize the store and release resources; later writes raise."""
        pass


# --8<-- [end:io-backend-interface]


# --8<-- [start:frame-backend-interface]
@runtime_checkable
class FrameIOBackend(Protocol):
    """Interface for a DataFrame IO backend."""

    def add_table(self, schema: FrameSchema) -> None:
        """Create storage for the frames a schema describes.

        Adding the same schema again is a no-op; a different one raises
        ``ValueError``.

        Parameters
        ----------
        schema : FrameSchema
            Column names, in order, mapped to arrays of their dtypes. Includes
            the ``time`` column and, for ensembles, the ``ensemble`` column.
        """
        pass

    def write(self, x: pd.DataFrame | cudf.DataFrame) -> None:
        """Write the rows of a frame, keyed by its ``time`` and ``ensemble`` columns.

        Rows for one key may arrive over several writes; they are visible to
        readers once flushed. Writing a key again after a flush replaces it.

        Parameters
        ----------
        x : pd.DataFrame | cudf.DataFrame
            pandas or cuDF frame holding the schema's columns. It is never
            modified.
        """
        pass

    def flush(self) -> None:
        """Block until every earlier write is visible to readers of the store."""
        pass

    def close(self) -> None:
        """Flush, finalize the store and release resources; later writes raise."""
        pass


# --8<-- [end:frame-backend-interface]
