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

"""Run Earth2Studio repository lint rules.

Usage:
    python test/_lint/lint.py               # run all rules
    python test/_lint/lint.py --list        # list rules
    python test/_lint/lint.py --select E2S001 earth2studio/data

Exit codes: 0 clean, 1 violations, 2 usage or scan errors.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e2s_lint.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
