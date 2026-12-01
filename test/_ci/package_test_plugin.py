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

"""Select model-package tests before fixtures run, consistently across CI jobs."""

import json
import os
import secrets
from pathlib import Path

import pytest
from sampling import percentage, selected


def enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def pytest_addoption(parser) -> None:
    group = parser.getgroup("model packages")
    group.addoption(
        "--package",
        action="store_true",
        default=False,
        help="test model packages using CI cache",
    )
    group.addoption(
        "--package-download",
        action="store_true",
        default=False,
        help="test auto model package downloads and generate cache",
    )
    group.addoption(
        "--model-package-percent",
        type=percentage,
        default=os.getenv("EARTH2STUDIO_MODEL_PACKAGE_PERCENT", "100"),
        help="percentage probability of selecting each package test (default: 100)",
    )
    group.addoption(
        "--package-seed",
        default=os.getenv("EARTH2STUDIO_PACKAGE_SEED"),
        help="shared sampling seed; reuse to reproduce selection across jobs",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers", "package: model package test, sampled before fixture setup"
    )
    config.addinivalue_line(
        "markers", "package_download: model download test requiring explicit opt-in"
    )
    try:
        config._package_percent = percentage(config.getoption("model_package_percent"))
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    config._package_seed = config.getoption("package_seed") or secrets.token_hex(16)
    config._package_selection = {}


def pytest_report_header(config) -> str:
    return (
        f"package sampling: {config._package_percent:g}%, "
        f"seed={config._package_seed}"
    )


def pytest_collection_modifyitems(config, items) -> None:
    packages = config.getoption("package") or enabled("EARTH2STUDIO_TEST_PACKAGES")
    downloads = config.getoption("package_download") or enabled(
        "EARTH2STUDIO_DOWNLOAD_PACKAGES"
    )
    for item in items:
        if item.get_closest_marker("package_download") and not downloads:
            item.add_marker(pytest.mark.skip(reason="need --package-download option"))
        if not item.get_closest_marker("package"):
            continue
        keep = selected(
            item.nodeid,
            config._package_seed,
            config._package_percent if packages else 0,
        )
        config._package_selection[item.nodeid] = keep
        if not keep:
            reason = (
                "package test not sampled"
                if packages
                else "need --package option to run model package tests"
            )
            item.add_marker(pytest.mark.skip(reason=reason))


def pytest_collection_finish(session) -> None:
    config = session.config
    if directory := os.getenv("EARTH2STUDIO_PACKAGE_REPORT_DIR"):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        # Each pytest invocation (including supervised data children) owns a file.
        report = path / f"package-selection-{os.getpid()}.json"
        report.write_text(
            json.dumps(
                {
                    "seed": config._package_seed,
                    "percent": config._package_percent,
                    "tests": config._package_selection,
                },
                indent=2,
            )
            + "\n"
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (
        not report.failed
        or call.excinfo is None
        or not item.get_closest_marker("package")
        or call.when not in ("setup", "call")
    ):
        return
    error = call.excinfo.value
    network_modules = (
        "requests.",
        "httpx.",
        "httpcore.",
        "aiohttp.",
        "urllib3.",
        "urllib.request",
        "http.client",
        "huggingface_hub.file_download",
        "huggingface_hub.hf_file_system",
        "botocore.",
    )
    network_timeout = any(
        "Timeout" in cls.__name__ and cls.__module__.startswith(network_modules)
        for cls in type(error).__mro__
    )
    deadline = isinstance(error, TimeoutError) or (
        isinstance(error, pytest.fail.Exception)
        and str(error).startswith("Timeout (")
        and "from pytest-timeout" in str(error)
    )
    network_stack = any(
        entry.frame.f_globals.get("__name__", "").startswith(network_modules)
        or entry.frame.f_globals.get("__name__") in ("socket", "ssl")
        for entry in call.excinfo.traceback
    )
    if network_timeout or (deadline and network_stack):
        report.outcome = "skipped"
        report.wasxfail = "package network timeout"
