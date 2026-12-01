# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared collection-time sampling for model packages and live downloads."""

import hashlib
import json
import math
import os
from pathlib import Path


def percentage(value: str) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("test percentage must be finite and between 0 and 100")
    return value


def selected(nodeid: str, seed: str, percent: float) -> bool:
    # Independent of collection order, jobs, restarts and Python's hash seed.
    # Leave model/global RNG state untouched. The endpoints select none/all.
    digest = hashlib.sha256(json.dumps([seed, nodeid]).encode()).digest()
    return int.from_bytes(digest, "big") < percent / 100 * 2**256


def write_selection(directory: str | None, kind: str, **fields: object) -> None:
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{kind}-selection-{os.getpid()}.json").write_text(
            json.dumps(fields, indent=2) + "\n"
        )
