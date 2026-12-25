---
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
# Site-wide scorecard defaults, read by docs/generate_scorecard.py.
#
# labels: fallback display names for models that have no config/<model>.md
#         (a per-model config's `label:` always wins).
# metrics.lower_is_better: metrics whose skill curves read "lower is better";
#         drives the plot's subtitle. Anything not listed reads higher-better
#         (acc) or has its own rule (spread_skill targets 1.0, and
#         ensemble_variance, the Spread, should match the ensemble-mean RMSE).
# baselines: reference runs (exported like any model) that the plot overlays
#         as dashed lines instead of giving them their own scorecard pages.
baselines:
  persistence: Persistence
  climatology: Climatology
# initializations: alternative initial-condition sources. A model scored
#         from these analyses is exported as eval_scores_<model>_<key>*.json
#         beside its ERA5 run; its page gets an Initialization selector in
#         the plot, a one-line bullet (the `description`) in the
#         Initialization section ahead of the plot, and the `reference` joins
#         the page's Reference section, rather than a scorecard of its own.
#         docs/scorecard/methodology.md holds the details. A plain string is
#         the label alone.
#         `standalone: true` marks a campaign scored against its own truth,
#         so the plot draws no baselines beside it.
#         `default_hour` is the Init hour split the plot opens on for that
#         initialization, such as 06Z+18Z (an hour group of
#         recipes/eval/scorecard/export_scores.py).
#         A run from a different year than the ERA5 run adds a Year selector
#         to the plot.
initializations:
  healda:
    label: HealDA v2
    default_hour: 06Z+18Z
    description: started from HealDA v2 analyses, scored against ERA5.
    reference: >-
      Gupta, A., Subramaniam, A., Pritchard, M. S., Kashinath, K., Frolov, S.,
      Lieberman, K., ... & Brenowitz, N. D. (2026). HealDA: Highlighting the
      importance of initial errors in end-to-end AI weather forecasts. arXiv
      preprint [arXiv:2601.17636](https://arxiv.org/abs/2601.17636).
  ifs:
    label: IFS
    standalone: true
    default_hour: 06Z+18Z
    description: >-
      a separate 2026 scorecard, started from and scored against IFS analyses.
labels:
  fcn3: FCN3
  aurora: Aurora
  sfno: SFNO
  fengwu: FengWu
  ucast: UCast
  graphcast: GraphCast
  graphcast_small: GraphCast-small
  pangu3: Pangu (3 h)
  pangu6: Pangu (6 h)
  pangu24: Pangu (24 h)
# data_sources: display names for earth2studio data source classes shown in
#         the Evaluation table (falls back to the raw class name).
data_sources:
  ARCO: ERA5 (ARCO)
  ARCO_ERA5: ERA5 (ARCO)
  ARCO_ERA5+NCAR_ERA5: ERA5 (ARCO and NCAR)
  NCAR_ERA5: ERA5 (NCAR)
  GFS: GFS
  HRRR: HRRR
  HealDAv2: HealDA v2 analyses
  IFS: IFS analyses (ECMWF open data)
  ARCO_ERA5T: ERA5T (ARCO)
  IFS+ARCO_ERA5T: IFS analyses (ECMWF open data), filled from ERA5T
metrics:
  lower_is_better: [rmse, mae, lsd, ensemble_mean_mse, crps]
---
