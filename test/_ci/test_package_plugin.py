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

"""Exercise sampling in real pytest processes without model/GPU dependencies."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sampling import percentage
from summarize_results import render, render_console, results

SOURCE = """
import pytest
from pathlib import Path

@pytest.fixture
def checkpoint(request):
    with open('executed.txt', 'a') as stream:
        stream.write(request.node.nodeid + '\\n')

@pytest.mark.package
@pytest.mark.parametrize('case', range(100))
def test_model(case, checkpoint):
    pass

@pytest.mark.package_download
def test_download():
    Path('downloaded').touch()

def test_unit():
    Path('unit-ran').touch()
"""


def test_summary_prioritizes_failures(tmp_path):
    outcomes = {
        "test_a.py::test_skipped": "SKIPPED",
        "test_b.py::test_passed": "PASSED",
        "test_c.py::test_expected": "XFAIL",
        "test_d.py::test_interrupted": "INTERRUPTED",
        "test_z.py::test_failed": "FAILED",
        "test_pending.py::test_pending": "NOT RUN",
    }
    events = [
        {"event": "collected", "marked": {node: ["package"] for node in outcomes}}
    ]
    for node, status in outcomes.items():
        if status == "NOT RUN":
            continue
        events.append({"event": "phase", "nodeid": node})
        if status == "INTERRUPTED":
            continue
        events.extend(
            [
                {
                    "event": "report",
                    "nodeid": node,
                    "phase": "call",
                    "outcome": status,
                    "reason": "bad <value> | detail" if status == "FAILED" else "",
                },
                {"event": "finished", "nodeid": node},
            ]
        )
    (tmp_path / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events)
    )

    summary = render(tmp_path)
    visible = summary.split("<details>", 1)[0]
    assert "test_z.py::test_failed" in visible
    assert "test_d.py::test_interrupted" in visible
    assert "bad &lt;value&gt; &#124; detail" in visible
    assert visible.index("test_z.py::test_failed") < visible.index(
        "### Model checkpoints"
    )
    assert "4 test cases attempted" in visible
    for status in outcomes.values():
        assert f"**1 {status}**" in visible
    assert "test_a.py" not in visible
    assert "test_pending.py" not in visible
    assert "test_a.py" in summary
    assert "test_pending.py" in summary
    assert "Live data sources" not in summary

    console = render_console(tmp_path)
    assert "FAIL        z / failed" in console
    assert "bad <value> | detail" in console
    assert console.index("z / failed") < console.index("b / passed")
    assert "1 skipped" in console
    assert "1 not run" in console
    assert "a / skipped" not in console
    assert "pending / pending" not in console
    assert "test_z.py" not in console
    assert "<details>" not in console
    assert "**" not in console
    assert "&#124;" not in console


def run_sample(
    tmp_path, *options, files=("test_models.py",), overrides=None, live=False
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "test_models.py").write_text(
        SOURCE.replace("@pytest.mark.package\n", "@pytest.mark.live\n")
        if live
        else SOURCE
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("EARTH2STUDIO_", "PYTEST_", "DATA_TEST_"))
    }
    env.update(
        PYTHONPATH=str(Path(__file__).parent),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        EARTH2STUDIO_PACKAGE_REPORT_DIR=str(tmp_path / "selection"),
        EARTH2STUDIO_LIVE_DOWNLOAD_REPORT_DIR=str(tmp_path / "selection"),
        EARTH2STUDIO_TEST_REPORT_DIR=str(tmp_path / "results"),
    )
    env.update(overrides or {})
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "package_test_plugin",
            "-p",
            "data_test_plugin",
            "--noconftest",
            "-c",
            "/dev/null",
            "--rootdir=.",
            "-q",
            *options,
            *files,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    prefix = "live" if live else "package"
    reports = list((tmp_path / "selection").glob(f"{prefix}-selection-*.json"))
    report = json.loads(reports[0].read_text()) if reports else None
    return result, report


@pytest.mark.parametrize("live", [False, True])
def test_zero_percent_skips_fixtures_and_downloads(tmp_path, live):
    options = (
        ("--live=sampled", "--live-download-percent=0")
        if live
        else ("--package", "--model-package-percent=0")
    )
    result, report = run_sample(tmp_path, *options, live=live)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not any(report["tests"].values())
    assert not (tmp_path / "executed.txt").exists()
    assert "No checks ran" in render(tmp_path)
    assert (tmp_path / "unit-ran").exists()
    assert not (tmp_path / "downloaded").exists()


def test_sampling_is_repeatable_across_shards_and_runs(tmp_path):
    options = ("--package", "--model-package-percent=25", "--package-seed=nightly-123")
    result, report = run_sample(tmp_path / "whole", *options)
    assert result.returncode == 0, result.stdout + result.stderr
    selected = {node for node, keep in report["tests"].items() if keep}
    assert 0 < len(selected) < 100
    assert set((tmp_path / "whole/executed.txt").read_text().splitlines()) == selected
    for index, nodes in enumerate(
        (list(report["tests"])[:50], list(report["tests"])[50:])
    ):
        result, shard = run_sample(
            tmp_path / str(index), *options, files=tuple(reversed(nodes))
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert shard["tests"] == {node: report["tests"][node] for node in nodes}
    result, changed = run_sample(
        tmp_path / "changed", *options, "--package-seed=nightly-124"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert changed["tests"] != report["tests"]


def test_package_opt_in_and_download_opt_in_are_independent(tmp_path):
    result, report = run_sample(tmp_path, "--package-download")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not any(report["tests"].values())
    assert not (tmp_path / "executed.txt").exists()
    assert (tmp_path / "downloaded").exists()
    result, report = run_sample(
        tmp_path / "enabled",
        "--model-package-percent=100",
        overrides={
            "EARTH2STUDIO_TEST_PACKAGES": "true",
            "EARTH2STUDIO_DOWNLOAD_PACKAGES": "yes",
            "EARTH2STUDIO_PACKAGE_PERCENT": "0",
            "EARTH2STUDIO_PACKAGE_SEED": "shared-seed",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(report["tests"].values())
    assert report["seed"] == "shared-seed"
    assert len((tmp_path / "enabled/executed.txt").read_text().splitlines()) == 100
    assert (tmp_path / "enabled/downloaded").exists()
    assert {case["status"] for case in results(tmp_path / "enabled").values()} == {
        "PASSED"
    }
    assert "100 test cases attempted" in render(tmp_path / "enabled")


def test_live_filter_overrides_package_selection(tmp_path):
    (tmp_path / "test_live.py").write_text(
        "import pytest\n"
        "@pytest.mark.live\n@pytest.mark.package\n"
        "def test_live():\n    raise AssertionError('live call executed')\n"
    )
    result, report = run_sample(
        tmp_path,
        "-p",
        "data_test_plugin",
        "--package",
        "--live=none",
        files=("test_models.py", "test_live.py"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["tests"]["test_live.py::test_live"] is True
    assert "101 passed, 2 skipped" in result.stdout


def test_invalid_percentage_fails_before_execution(tmp_path):
    for value in ("-1", "101", "nan", "inf", "invalid"):
        with pytest.raises(ValueError):
            percentage(value)
    result, _ = run_sample(tmp_path, "--package", "--model-package-percent=101")
    assert result.returncode == 4
    assert not (tmp_path / "unit-ran").exists()


def test_package_network_timeouts(tmp_path):
    (tmp_path / "test_timeouts.py").write_text("""
import http.client
import socket
import threading
import time
import pytest

@pytest.fixture
def download(request):
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen()
        def stall():
            with server.accept()[0] as connection:
                connection.recv(4096)
                time.sleep(2)
        threading.Thread(target=stall, daemon=True).start()
        client = http.client.HTTPConnection(
            *server.getsockname(), timeout=request.param
        )
        try:
            client.request('GET', '/')
            client.getresponse()
        finally:
            client.close()

@pytest.mark.package
@pytest.mark.timeout(0.5, method='signal')
@pytest.mark.parametrize('download', [0.1, 10], indirect=True)
def test_download_timeout(download):
    pass

@pytest.mark.package
@pytest.mark.timeout(0.1, method='signal')
def test_compute_timeout():
    time.sleep(2)

@pytest.mark.package
def test_assertion():
    assert False

@pytest.mark.parametrize('download', [0.1], indirect=True)
def test_unmarked_timeout(download):
    pass
""")
    result, _ = run_sample(
        tmp_path,
        "--package",
        "-p",
        "pytest_timeout",
        files=("test_timeouts.py",),
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "2 failed, 2 xfailed, 1 error" in result.stdout, (
        result.stdout + result.stderr
    )
    cases = results(tmp_path)
    assert len(cases) == 4
    assert sorted(case["status"] for case in cases.values()) == [
        "FAILED",
        "FAILED",
        "XFAIL",
        "XFAIL",
    ]
    summary = render(tmp_path)
    assert "package network timeout" in summary
    assert "test_timeouts.py::test_assertion" in summary
    assert "4 test cases attempted" in summary
