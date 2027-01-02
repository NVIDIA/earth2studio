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
label: WeatherNext 2
category: Prognostic models
px_class: WeatherNext2
short: WeatherNext 2 is Google DeepMind's operational probabilistic medium-range forecast model.
---

WeatherNext 2 is Google DeepMind's operational medium-range forecast
model, a functional generative network. Each forecast step draws one
noise vector for the whole globe and perturbs the network's parameters
with it, so each member stays a physically coherent forecast. Google
DeepMind trained four checkpoints independently on data through 2024 and
fine-tuned them on ECMWF HRES analyses. The ensemble scored here runs 16 members from
each checkpoint, 64 members in all, at 0.25°. It consumes the two most
recent analysis frames, t-6 h and t0, and advances in six-hour steps. Its
outputs include vertical velocity, 100 m wind, sea-surface temperature,
and six-hour precipitation.

## Reference

Google DeepMind (2025). Skillful joint probabilistic weather forecasting
from marginals. [arXiv:2506.10772](https://arxiv.org/abs/2506.10772).

Google DeepMind (2025). WeatherNext pretrained models.
[github.com/google-deepmind/weathernext](https://github.com/google-deepmind/weathernext#provided-pretrained-models).
