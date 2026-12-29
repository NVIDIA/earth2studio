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

"""Categorical (contingency table) verification scores.

Forecast and observation are both converted to binary events with the rule
``value >= threshold``. Every grid point then falls into one of four cells:

=================  ===================  =====================
                   Observed event       Observed non-event
=================  ===================  =====================
Forecast event     hits (a)             false alarms (b)
Forecast no event  misses (c)           correct negatives (d)
=================  ===================  =====================

The cells are accumulated as weighted fractions over the reduction dimensions,
so latitude weights apply and ``batch_update`` pools counts across calls. The
running score is a ratio of the pooled cells, not an average of per-batch
scores. Definitions follow the WWRP/WGNE Joint Working Group on Forecast
Verification Research: https://jwgfvr.github.io/forecastverification/
"""

from __future__ import annotations

import numpy as np
import torch
import xarray as xr
from numpy.typing import ArrayLike

from earth2studio.statistics.moments import mean
from earth2studio.statistics.utils import _align_xy, _output_signature
from earth2studio.utils.cupy import from_torch
from earth2studio.utils.type import CoordinateSystem


def _output_dtype(dtype: np.dtype) -> np.dtype:
    """Scores are float64 for float64 input and float32 otherwise."""
    return np.dtype(np.float64) if dtype == np.float64 else np.dtype(np.float32)


def _events(data: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
    """Event mask with a trailing threshold axis.

    Floating inputs are compared with the thresholds rounded to their own dtype,
    so a value equal to a threshold in that precision is an event. Other inputs
    are compared in float64, so fractional thresholds are not truncated.
    """
    if data.is_floating_point():
        thresholds = thresholds.to(data.dtype)
    return data[..., None] >= thresholds


def _safe_ratio(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Divide, returning NaN where the denominator is zero (score undefined)."""
    nan = torch.full_like(num, float("nan"))
    return torch.where(den != 0, num / torch.where(den != 0, den, 1), nan)


class _contingency_score:
    """Base class for scores computed from a 2x2 contingency table.

    Subclasses implement :meth:`_score` from the hit, miss, false alarm and
    correct negative fractions.

    Parameters
    ----------
    reduction_dimensions : list[str]
        Dimensions to pool the contingency table over. Must not be empty.
        Example: ['lat', 'lon']
    thresholds : ArrayLike
        Event thresholds. An event occurs where ``value >= threshold``. The
        output has a trailing ``threshold`` dimension.
    weights : torch.Tensor | np.ndarray | None, optional
        Weights over the reduction dimensions, for example latitude weights.
        Must have one axis per reduction dimension, in the order those
        dimensions appear in ``x``. By default None.
    batch_update : bool, optional
        Pool the contingency table over every call. Each call returns the score
        of the pooled table. A NaN pooled into a slice keeps that slice NaN on
        later calls. By default False.
    """

    _name = "contingency_score"

    def __init__(
        self,
        reduction_dimensions: list[str],
        thresholds: ArrayLike,
        weights: torch.Tensor | np.ndarray | None = None,
        batch_update: bool = False,
    ):
        if not isinstance(reduction_dimensions, (list, tuple)):
            raise ValueError("reduction_dimensions must be a list of dimension names.")
        if not reduction_dimensions:
            raise ValueError(f"{self._name} requires at least one reduction dimension.")
        if len(set(reduction_dimensions)) != len(reduction_dimensions):
            raise ValueError("reduction_dimensions must not contain duplicates.")
        thresholds = np.asarray(thresholds, dtype=np.float64)
        if thresholds.ndim > 1 or thresholds.size == 0:
            raise ValueError("thresholds must be a non-empty scalar or 1D array.")
        if not np.all(np.isfinite(thresholds)):
            raise ValueError("thresholds must be finite.")
        # float64 for finding events, float32 for the coordinate (as in brier_score)
        self._event_thresholds = np.atleast_1d(thresholds)
        self.thresholds = self._event_thresholds.astype(np.float32)
        if np.unique(self.thresholds).size != self.thresholds.size:
            raise ValueError("thresholds must be distinct in float32.")
        self._reduction_dimensions = list(reduction_dimensions)
        self.batch_update = batch_update
        # One running mean per cell. Ratios of the means equal ratios of the
        # weighted counts.
        self._cells = [
            mean(self._reduction_dimensions, weights=weights, batch_update=batch_update)
            for _ in range(4)
        ]

    def __str__(self) -> str:
        return "_".join(self._reduction_dimensions + [self._name])

    @property
    def reduction_dimensions(self) -> list[str]:
        return self._reduction_dimensions

    def output_coords(self, input_coords: CoordinateSystem) -> CoordinateSystem:
        """Output coordinate system of the computed metric, corresponding to the
        given input coordinates

        Parameters
        ----------
        input_coords : CoordinateSystem
            Input coordinate system to transform into output_coords

        Returns
        -------
        CoordinateSystem
            Coordinate system of the metric output
        """
        return _output_signature(
            input_coords,
            self._reduction_dimensions,
            add={"threshold": self.thresholds.copy()},
            dtype=_output_dtype(input_coords.dtype),
        )

    def _score(
        self,
        hits: torch.Tensor,
        misses: torch.Tensor,
        false_alarms: torch.Tensor,
        correct_negatives: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, x: xr.DataArray, y: xr.DataArray) -> xr.DataArray:
        """Apply the metric to forecast `x` and observation `y`, reducing over
        `reduction_dimensions`. `y` must have the same dimensions and coordinate
        values as `x`. It is transposed to `x`'s order, not broadcast. A NaN in
        either input makes the score NaN for the slices it is pooled into.

        Parameters
        ----------
        x : xr.DataArray
            Forecast array. `reduction_dimensions` must be in its dimensions.
        y : xr.DataArray
            Observation array with the same dimensions as `x`.

        Returns
        -------
        xr.DataArray
            Score with the reduction dimensions removed and a trailing
            `threshold` dimension. Undefined scores (zero denominator) are NaN.
        """
        if "threshold" in x.dims or "threshold" in y.dims:
            raise ValueError(
                f"Dimension 'threshold' cannot be present in {self._name} inputs."
            )
        for d in self._reduction_dimensions:
            if d not in x.dims:
                raise ValueError(f"Reduction dimension {d} not found in x.")
        y = _align_xy(x, y)
        x_t, _ = x.e2s.to_torch()
        y_t, _ = y.e2s.to_torch()
        out_dtype = _output_dtype(x.dtype)
        dtype = torch.float64 if out_dtype == np.float64 else torch.float32
        thresholds = torch.as_tensor(
            self._event_thresholds, dtype=torch.float64, device=x_t.device
        )
        fc = _events(x_t, thresholds)
        ob = _events(y_t, thresholds)

        invalid = (torch.isnan(x_t) | torch.isnan(y_t))[..., None]
        nan = torch.tensor(float("nan"), dtype=torch.float64, device=x_t.device)
        signature = _output_signature(
            x, add={"threshold": self.thresholds.copy()}, dtype=np.float64
        )
        cells = (fc & ob, ~fc & ob, fc & ~ob, ~fc & ~ob)
        h, m, f, c = (
            cell_mean(
                from_torch(torch.where(invalid, nan, cell.double()), signature)
            ).e2s.to_torch()[0]
            for cell, cell_mean in zip(cells, self._cells)
        )
        score = self._score(h, m, f, c)
        return from_torch(score.to(dtype), self.output_coords(x))


class pod(_contingency_score):
    """Probability of detection (hit rate), ``hits / (hits + misses)``.

    Range 0 to 1, perfect score 1. Undefined (NaN) when no event is observed.

    Parameters
    ----------
    reduction_dimensions : list[str]
        Dimensions to pool the contingency table over. Must not be empty.
        Example: ['lat', 'lon']
    thresholds : ArrayLike
        Event thresholds. An event occurs where ``value >= threshold``. The
        output has a trailing ``threshold`` dimension.
    weights : torch.Tensor | np.ndarray | None, optional
        Weights over the reduction dimensions, for example latitude weights.
        Must have one axis per reduction dimension, in the order those
        dimensions appear in ``x``. By default None.
    batch_update : bool, optional
        Pool the contingency table over every call. Each call returns the score
        of the pooled table. A NaN pooled into a slice keeps that slice NaN on
        later calls. By default False.
    """

    _name = "pod"

    def _score(
        self,
        hits: torch.Tensor,
        misses: torch.Tensor,
        false_alarms: torch.Tensor,
        correct_negatives: torch.Tensor,
    ) -> torch.Tensor:
        return _safe_ratio(hits, hits + misses)


class far(_contingency_score):
    """False alarm ratio, ``false_alarms / (hits + false_alarms)``.

    Range 0 to 1, perfect score 0. Undefined (NaN) when no event is forecast.

    Parameters
    ----------
    reduction_dimensions : list[str]
        Dimensions to pool the contingency table over. Must not be empty.
        Example: ['lat', 'lon']
    thresholds : ArrayLike
        Event thresholds. An event occurs where ``value >= threshold``. The
        output has a trailing ``threshold`` dimension.
    weights : torch.Tensor | np.ndarray | None, optional
        Weights over the reduction dimensions, for example latitude weights.
        Must have one axis per reduction dimension, in the order those
        dimensions appear in ``x``. By default None.
    batch_update : bool, optional
        Pool the contingency table over every call. Each call returns the score
        of the pooled table. A NaN pooled into a slice keeps that slice NaN on
        later calls. By default False.
    """

    _name = "far"

    def _score(
        self,
        hits: torch.Tensor,
        misses: torch.Tensor,
        false_alarms: torch.Tensor,
        correct_negatives: torch.Tensor,
    ) -> torch.Tensor:
        return _safe_ratio(false_alarms, hits + false_alarms)


class csi(_contingency_score):
    """Critical success index (threat score),
    ``hits / (hits + misses + false_alarms)``.

    Range 0 to 1, perfect score 1. Undefined (NaN) when the event is neither
    forecast nor observed.

    Parameters
    ----------
    reduction_dimensions : list[str]
        Dimensions to pool the contingency table over. Must not be empty.
        Example: ['lat', 'lon']
    thresholds : ArrayLike
        Event thresholds. An event occurs where ``value >= threshold``. The
        output has a trailing ``threshold`` dimension.
    weights : torch.Tensor | np.ndarray | None, optional
        Weights over the reduction dimensions, for example latitude weights.
        Must have one axis per reduction dimension, in the order those
        dimensions appear in ``x``. By default None.
    batch_update : bool, optional
        Pool the contingency table over every call. Each call returns the score
        of the pooled table. A NaN pooled into a slice keeps that slice NaN on
        later calls. By default False.
    """

    _name = "csi"

    def _score(
        self,
        hits: torch.Tensor,
        misses: torch.Tensor,
        false_alarms: torch.Tensor,
        correct_negatives: torch.Tensor,
    ) -> torch.Tensor:
        return _safe_ratio(hits, hits + misses + false_alarms)


class ets(_contingency_score):
    """Equitable threat score (Gilbert skill score). CSI adjusted for the hits
    expected by chance, ``hits_random = (hits + misses) (hits + false_alarms) / total``:

    ``(hits - hits_random) / (hits + misses + false_alarms - hits_random)``

    Range -1/3 to 1, perfect score 1, no skill 0. Undefined (NaN) when the
    denominator is zero, for example when the event is never or always observed
    and forecast.

    Parameters
    ----------
    reduction_dimensions : list[str]
        Dimensions to pool the contingency table over. Must not be empty.
        Example: ['lat', 'lon']
    thresholds : ArrayLike
        Event thresholds. An event occurs where ``value >= threshold``. The
        output has a trailing ``threshold`` dimension.
    weights : torch.Tensor | np.ndarray | None, optional
        Weights over the reduction dimensions, for example latitude weights.
        Must have one axis per reduction dimension, in the order those
        dimensions appear in ``x``. By default None.
    batch_update : bool, optional
        Pool the contingency table over every call. Each call returns the score
        of the pooled table. A NaN pooled into a slice keeps that slice NaN on
        later calls. By default False.
    """

    _name = "ets"

    def _score(
        self,
        hits: torch.Tensor,
        misses: torch.Tensor,
        false_alarms: torch.Tensor,
        correct_negatives: torch.Tensor,
    ) -> torch.Tensor:
        # Closed form of the definition above, multiplied through by total. It
        # avoids dividing by total and gives exactly 0 / 0 for a table with
        # only hits.
        total = hits + misses + false_alarms + correct_negatives
        cross = hits * correct_negatives - misses * false_alarms
        return _safe_ratio(cross, (misses + false_alarms) * total + cross)


class frequency_bias(_contingency_score):
    """Frequency bias, ``(hits + false_alarms) / (hits + misses)``. The ratio of
    forecast to observed event frequency.

    Range 0 to infinity, perfect score 1. Values above 1 mean the event is
    overforecast. Undefined (NaN) when no event is observed.

    Parameters
    ----------
    reduction_dimensions : list[str]
        Dimensions to pool the contingency table over. Must not be empty.
        Example: ['lat', 'lon']
    thresholds : ArrayLike
        Event thresholds. An event occurs where ``value >= threshold``. The
        output has a trailing ``threshold`` dimension.
    weights : torch.Tensor | np.ndarray | None, optional
        Weights over the reduction dimensions, for example latitude weights.
        Must have one axis per reduction dimension, in the order those
        dimensions appear in ``x``. By default None.
    batch_update : bool, optional
        Pool the contingency table over every call. Each call returns the score
        of the pooled table. A NaN pooled into a slice keeps that slice NaN on
        later calls. By default False.
    """

    _name = "frequency_bias"

    def _score(
        self,
        hits: torch.Tensor,
        misses: torch.Tensor,
        false_alarms: torch.Tensor,
        correct_negatives: torch.Tensor,
    ) -> torch.Tensor:
        return _safe_ratio(hits + false_alarms, hits + misses)
