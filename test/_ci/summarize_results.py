# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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

"""Render checkpoint and live-test outcomes from incremental pytest events."""

import html
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


def results(root: Path) -> dict:
    cases = {}
    paths = sorted(root.glob("results/*.jsonl")) + sorted(root.rglob("events.jsonl"))
    for path in paths:
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # A terminated worker may leave an unfinished final record.
            if event["event"] == "collected":
                for node, kinds in event.get("marked", {}).items():
                    cases.setdefault(
                        node, dict(kinds=kinds, status="NOT RUN", reason="")
                    )
            node = event.get("nodeid")
            if node not in cases:
                continue
            case = cases[node]
            if event["event"] == "phase":
                case["pending"] = True
            elif event["event"] == "finished":
                case["pending"] = False
            elif event["event"] == "report":
                status = event["outcome"]
                if status == "PASSED" and event["phase"] != "call":
                    continue
                if case["status"] == "FAILED" and status != "FAILED":
                    continue
                case["status"] = status
                detail = event.get("reason") or event.get("detail", "")
                lines = [line.strip() for line in detail.splitlines() if line.strip()]
                case["reason"] = (
                    (lines[0] if event.get("reason") else lines[-1])[:240]
                    if lines
                    else ""
                )
    for case in cases.values():
        if case.get("pending") and case["status"] not in {"FAILED", "XFAIL"}:
            case.update(
                status="INTERRUPTED", reason="Process ended before test completion"
            )
    return cases


def cell(value: str) -> str:
    return html.escape(value).replace("|", "&#124;").replace("\n", " ")


def render_console(root: Path) -> str:
    cases = results(root)
    lines = [f"Checkpoint and live-test results: {root.name}", ""]
    statuses = (
        "FAILED",
        "INTERRUPTED",
        "XFAIL",
        "XPASS",
        "PASSED",
        "SKIPPED",
        "NOT RUN",
    )
    labels = {"FAILED": "FAIL", "PASSED": "PASS"}
    for kind, title in (
        ("package", "Model checkpoints"),
        ("live", "Live data sources"),
    ):
        selected = {node: case for node, case in cases.items() if kind in case["kinds"]}
        if not selected:
            continue
        counts = Counter(case["status"] for case in selected.values())
        lines.extend(
            [
                title
                + ": "
                + " / ".join(
                    f"{counts[status]} {status.lower()}"
                    for status in statuses
                    if counts[status]
                ),
                "",
            ]
        )
        for node, case in sorted(
            selected.items(),
            key=lambda item: (statuses.index(item[1]["status"]), item[0]),
        ):
            status = case["status"]
            if status in {"SKIPPED", "NOT RUN"}:
                continue
            module, *parts = node.split("::")
            name = Path(module).stem.removeprefix("test_")
            test = " / ".join(parts).removeprefix(f"test_{name}_").removeprefix("test_")
            lines.append(f"  {labels.get(status, status):<11} {name} / {test}")
            if status != "PASSED" and case["reason"]:
                lines.append(f"              {case['reason']}")
        if counts["XFAIL"]:
            lines.append("  XFAIL is not a successful check.")
        lines.append("")
    if not cases:
        lines.extend(["No checkpoint or live-test results were recorded.", ""])
    lines.append(f"Full test IDs and logs: test-results-{root.name} artifact.")
    return "\n".join(lines) + "\n"


def render(root: Path) -> str:
    cases = results(root)
    lines = [f"## Checkpoint and live-test results — {cell(root.name)}", ""]
    statuses = (
        "PASSED",
        "FAILED",
        "XFAIL",
        "XPASS",
        "SKIPPED",
        "INTERRUPTED",
        "NOT RUN",
    )
    issues = [
        (node, case)
        for node, case in sorted(cases.items())
        if case["status"] in {"FAILED", "INTERRUPTED"}
    ]
    if issues:
        lines.extend(["### Failures and interrupted tests", ""])
        for node, case in issues[:30]:
            lines.append(f"- **{case['status']}** {cell(node)}: {cell(case['reason'])}")
        if len(issues) > 30:
            lines.append(f"- {len(issues) - 30} more results in the artifacts.")
        lines.append("")
    for kind, title in (
        ("package", "Model checkpoints"),
        ("live", "Live data sources"),
    ):
        selected = {node: case for node, case in cases.items() if kind in case["kinds"]}
        if not selected:
            continue
        lines.extend([f"### {title}", ""])
        totals = Counter(case["status"] for case in selected.values())
        checked = sum(
            case["status"] not in {"SKIPPED", "NOT RUN"} for case in selected.values()
        )
        if not checked:
            lines.append("No checks ran.")
        lines.append(
            f"{checked} test cases attempted: "
            + ", ".join(
                f"**{totals[status]} {status}**"
                for status in statuses
                if totals[status]
            )
            + "."
        )
        if totals["XFAIL"]:
            lines.append("XFAIL is not a successful check.")
        lines.append("")
        groups = defaultdict(Counter)
        for node, case in selected.items():
            groups[node.split("::")[0]][case["status"]] += 1
        for inactive in (False, True):
            modules = [
                (module, counts)
                for module, counts in sorted(groups.items())
                if (sum(counts.values()) == counts["SKIPPED"] + counts["NOT RUN"])
                == inactive
            ]
            if not modules:
                continue
            if inactive:
                lines.extend(
                    ["<details><summary>Modules with no tests run</summary>", ""]
                )
            lines.extend(
                [
                    "| Model/source test module | " + " | ".join(statuses) + " |",
                    "| --- | " + " | ".join("---:" for _ in statuses) + " |",
                ]
            )
            for module, counts in modules:
                lines.append(
                    f"| {cell(module)} | "
                    + " | ".join(str(counts[status]) for status in statuses)
                    + " |"
                )
            lines.append("")
            if inactive:
                lines.extend(["</details>", ""])
        issues = [
            (node, case)
            for node, case in sorted(selected.items())
            if case["status"] in {"XFAIL", "XPASS"}
        ]
        if issues:
            lines.extend(
                [
                    "<details><summary>Expected failures and unexpected passes</summary>",
                    "",
                ]
            )
            for node, case in issues[:30]:
                lines.append(
                    f"- **{case['status']}** {cell(node)}: "
                    + cell(
                        case["reason"] or "Process ended before a result was recorded"
                    )
                )
            if len(issues) > 30:
                lines.append(f"- {len(issues) - 30} more results in the artifacts.")
            lines.extend(["", "</details>", ""])
    if not cases:
        lines.extend(["No checkpoint or live-test results were recorded.", ""])
    lines.append(f"Full test IDs and logs: test-results-{cell(root.name)} artifact.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summary = render(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.md").write_text(summary)
    print(render_console(root), end="")
    if destination := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(destination, "a") as stream:
            stream.write(summary)
