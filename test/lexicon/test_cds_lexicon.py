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

import pytest
import torch

from earth2studio.lexicon import CDS_ERA5Lexicon


@pytest.mark.parametrize(
    "variable",
    [["t2m"], ["u10m", "v200"], ["msl", "t150", "q700"], ["t137k", "w1k", "cswc60k"]],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_cds_lexicon(variable, device):
    input = torch.randn(len(variable), 8).to(device)
    for v in variable:
        label, modifier = CDS_ERA5Lexicon[v]
        output = modifier(input)
        assert isinstance(label, str)
        assert input.shape == output.shape
        assert input.device == output.device


def test_cds_lexicon_deprecation_warning():
    """The legacy lexicon alias returns the canonical lexicon with a warning."""
    import earth2studio.lexicon as lexicon

    with pytest.warns(DeprecationWarning, match="CDSLexicon.*will be removed"):
        data_source_lexicon = lexicon.CDSLexicon

    assert data_source_lexicon is CDS_ERA5Lexicon


def test_cds_lexicon_model_levels():
    """Model level variables map to the complete dataset by parameter id."""
    assert CDS_ERA5Lexicon["t137k"][0] == "reanalysis-era5-complete::130::137"
    assert CDS_ERA5Lexicon["u1k"][0] == "reanalysis-era5-complete::131::1"
    for name in ("u", "v", "w", "t", "q", "clwc", "ciwc", "crwc", "cswc"):
        assert all(
            f"{name}{level}k" in CDS_ERA5Lexicon.VOCAB for level in range(1, 138)
        )
    assert "z137k" not in CDS_ERA5Lexicon.VOCAB and "t138k" not in CDS_ERA5Lexicon.VOCAB
