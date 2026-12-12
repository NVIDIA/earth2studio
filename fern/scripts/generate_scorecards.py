# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate static-first Fern scorecard pages from the MkDocs score exports.

The MkDocs scorecard remains the source of model metadata and evaluation data.
This script downloads only each model's primary JSON export, then writes
Fern-native MDX pages and lightweight SVG skill curves under ``docs/scorecards``.
"""

from __future__ import annotations

import html
import json
import math
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SOURCE_CONFIG = DOCS / "scorecard" / "config"
SOURCE_DATA = DOCS / "_static" / "scorecard"
OUTPUT = DOCS / "scorecards"
ASSETS = OUTPUT / "assets"
DATA_ROOT = (
    "https://huggingface.co/datasets/nvidia/earth2studio-assets"
    "/resolve/main/scorecard"
)
DATA_BROWSER = (
    "https://huggingface.co/datasets/nvidia/earth2studio-assets" "/tree/main/scorecard"
)
LEGACY = "https://nvidia.github.io/earth2studio/main/scorecard/generated"

sys.path.insert(0, str(DOCS))
import generate_scorecard as source  # noqa: E402


def yaml_string(value: str) -> str:
    """Return a JSON string, which is also a valid YAML string."""
    return json.dumps(value, ensure_ascii=False)


def model_names() -> list[str]:
    """Return scorecard model names from the maintained configuration files."""
    return sorted(
        path.stem for path in SOURCE_CONFIG.glob("*.md") if path.stem != "default"
    )


def ensure_data(model: str) -> Path:
    """Download the primary score export when it is not already cached."""
    target = SOURCE_DATA / f"eval_scores_{model}.json"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DATA_ROOT}/{model}/eval_scores_{model}.json"
    print(f"fetching {url}")
    urllib.request.urlretrieve(url, target)
    return target


def representative_series(doc: dict) -> tuple[str, str, list[float], list[float]]:
    """Select a stable metric and variable for the noninteractive fallback plot."""
    metric = "rmse" if "rmse" in doc["metrics"] else next(iter(doc["metrics"]))
    values_by_variable = doc["metrics"][metric]["values"]
    variable = next(
        (name for name in ("z500", "t2m", "msl", "mslp") if name in values_by_variable),
        next(iter(values_by_variable)),
    )
    raw_values = values_by_variable[variable]
    points = [
        (float(lead), float(value))
        for lead, value in zip(doc["lead_hours"], raw_values, strict=True)
        if value is not None and math.isfinite(float(value))
    ]
    if not points:
        raise ValueError(f"No finite {metric} values for {variable}")
    leads, values = zip(*points, strict=True)
    return metric, variable, list(leads), list(values)


def skill_svg(label: str, doc: dict) -> tuple[str, str, str]:
    """Return an accessible SVG line chart and the selected metric metadata."""
    metric, variable, leads, values = representative_series(doc)
    metric_label = doc["metrics"][metric]["label"]
    unit = doc.get("units", {}).get(variable, "")
    width, height = 840, 360
    left, right, top, bottom = 78, 24, 42, 62
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = min(leads), max(leads)
    y_min, y_max = min(values), max(values)
    if math.isclose(y_min, y_max):
        y_max = y_min + 1.0
    y_pad = (y_max - y_min) * 0.08
    y_min = max(0.0, y_min - y_pad)
    y_max += y_pad

    def x(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min or 1.0) * plot_w

    def y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    polyline = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(leads, values))
    grid: list[str] = []
    for i in range(5):
        ratio = i / 4
        yy = top + ratio * plot_h
        value = y_max - ratio * (y_max - y_min)
        grid.extend(
            [
                f'<line class="grid" x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}"/>',
                f'<text class="tick" x="{left-10}" y="{yy+4:.1f}" text-anchor="end">{value:.3g}</text>',
            ]
        )
    for i in range(5):
        ratio = i / 4
        xx = left + ratio * plot_w
        value = x_min + ratio * (x_max - x_min)
        grid.append(
            f'<text class="tick" x="{xx:.1f}" y="{height-bottom+24}" text-anchor="middle">{value:.0f}</text>'
        )

    title = f"{label} {metric_label} for {variable}"
    description = (
        f"{metric_label} for {variable} from {x_min:g} to {x_max:g} forecast hours."
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <title id="title">{html.escape(title)}</title>
  <desc id="desc">{html.escape(description)}</desc>
  <style>
    .axis {{ stroke: #777; stroke-width: 1; }}
    .grid {{ stroke: #d6d6d6; stroke-width: 1; }}
    .tick, .label {{ fill: #555; font: 14px system-ui, sans-serif; }}
    .chart-title {{ fill: #222; font: 600 17px system-ui, sans-serif; }}
    .curve {{ fill: none; stroke: #76b900; stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }}
    @media (prefers-color-scheme: dark) {{
      .axis {{ stroke: #aaa; }} .grid {{ stroke: #444; }}
      .tick, .label {{ fill: #ccc; }} .chart-title {{ fill: #f5f5f5; }}
    }}
  </style>
  <text class="chart-title" x="{left}" y="24">{html.escape(title)}</text>
  {"".join(grid)}
  <line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>
  <line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>
  <polyline class="curve" points="{polyline}"/>
  <text class="label" x="{left + plot_w / 2:.1f}" y="{height-14}" text-anchor="middle">Lead Time (Hours)</text>
  <text class="label" transform="translate(18 {top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle">{html.escape(metric_label)}{html.escape(f" ({unit})" if unit else "")}</text>
</svg>
"""
    return svg, metric_label, variable


def unindent_table(value: str) -> str:
    """Remove the indentation used for MkDocs collapsible content."""
    return "\n".join(
        line[4:] if line.startswith("    ") else line for line in value.splitlines()
    )


def horizon_noun(value: str) -> str:
    """Convert the source's adjective form to a standalone duration."""
    if value.endswith("-day"):
        return value.removesuffix("-day") + " days"
    if value.endswith("-hour"):
        return value.removesuffix("-hour") + " hours"
    return value


def page(model: str, doc: dict, conf: dict, metric: str, variable: str) -> str:
    """Build one Fern scorecard page."""
    label = conf["label"]
    kind = (
        f"{doc['members']}-member ensemble"
        if doc["kind"] == "prob"
        else "Deterministic forecast"
    )
    horizon = horizon_noun(source.horizon_text(doc["lead_hours"]))
    metrics = ", ".join(item["label"] for item in doc["metrics"].values())
    source_name = source.DATA_SOURCES.get(
        doc.get("ic_source"), doc.get("ic_source", "—")
    )
    verification = source.DATA_SOURCES.get(
        doc.get("verification_source"), doc.get("verification_source", "—")
    )
    years = "/".join(sorted({value[:4] for value in doc["initial_conditions"]}))
    variable_table = unindent_table(source.variables_table(doc))
    provenance = unindent_table(source.provenance_table(doc)).replace(
        "| | |\n|---|---|", "| Field | Value |\n| --- | --- |", 1
    )
    data_url = f"{DATA_BROWSER}/{model}"
    interactive_url = f"{LEGACY}/{model}/"
    extras = f"\n\n{conf['extras']}\n" if conf["extras"] else ""
    return f"""---
title: {yaml_string(f"{label} Scorecard")}
description: {yaml_string(conf["short"])}
layout: overview
---

{conf["description"]}

<CardGroup cols={{3}}>
  <Card title="Forecast Type" icon="fa-solid fa-layer-group">
    {kind}
  </Card>
  <Card title="Evaluation Campaign" icon="fa-solid fa-calendar-days">
    {len(doc["initial_conditions"])} initial conditions from {years}
  </Card>
  <Card title="Forecast Horizon" icon="fa-solid fa-clock">
    {horizon}
  </Card>
</CardGroup>

## Representative Skill Curve

![{label} {metric} for {variable}](./assets/{model}.svg)

<Note>

This static fallback shows {metric} for `{variable}`. Use the
[interactive {label} scorecard]({interactive_url}) to select other metrics,
variables, regions, initialization times, events, and baselines.

</Note>

## Evaluation

| Field | Value |
| --- | --- |
| Type | {kind} |
| Initial Conditions | {len(doc["initial_conditions"])} ({years}) |
| Initial Condition Source | {source_name} |
| Verification | {verification} |
| Lead Times | {doc["lead_hours"][0]} hours to {horizon} |
| Variables Scored | {len(doc["variables"])} |
| Metrics | {metrics} |

## Data and Reproducibility

The [published {label} score data]({data_url}) includes the primary JSON export
and available regional, seasonal, hourly, event, and initial-condition splits.
The [scorecard recipe](https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval/scorecard)
documents how to reproduce the evaluation.

<Accordion title="Run and Environment Details">

{provenance}

</Accordion>

## Scored Variables

<Accordion title="{len(doc["variables"])} Output Variables">

{variable_table}

</Accordion>{extras}"""


def index_page(cards: list[str]) -> str:
    """Build the scorecard landing page."""
    return f"""---
title: "Earth2Studio Scorecards"
description: "Explore forecast-skill evaluations for Earth2Studio models."
layout: overview
---

Scorecards report each model's forecast skill on a documented evaluation
campaign. They do not rank models or provide direct cross-model comparisons.

<Warning>

The scorecards are in beta. Evaluation coverage and model availability continue
to expand.

</Warning>

## Prognostic Model Scorecards

<CardGroup cols={{3}}>
{chr(10).join(cards)}
</CardGroup>

## Evaluation Resources

<CardGroup cols={{2}}>
  <Card title="Scorecard Data" icon="fa-solid fa-database" href="{DATA_BROWSER}">
    Download the published score exports and campaign splits.
  </Card>
  <Card title="Evaluation Recipe" icon="fa-solid fa-flask" href="https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval/scorecard">
    Reproduce inference, scoring, export, and provenance capture.
  </Card>
</CardGroup>
"""


def main() -> None:
    """Generate all Fern scorecard pages and static plots."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    expected = {"index.mdx"}
    cards: list[str] = []
    for model in model_names():
        doc = json.loads(ensure_data(model).read_text(encoding="utf-8"))
        conf = source.read_config(model)
        svg, metric, variable = skill_svg(conf["label"], doc)
        (ASSETS / f"{model}.svg").write_text(svg, encoding="utf-8")
        (OUTPUT / f"{model}.mdx").write_text(
            page(model, doc, conf, metric, variable), encoding="utf-8"
        )
        expected.update({f"{model}.mdx", f"assets/{model}.svg"})
        kind = (
            f"{doc['members']}-member ensemble"
            if doc["kind"] == "prob"
            else "Deterministic forecast"
        )
        cards.append(
            f'  <Card title="{conf["label"]}" icon="fa-solid fa-chart-line" '
            f'href="/earth2studio/scorecards/{model}">\n'
            f"    {kind} · {len(doc['variables'])} variables · "
            f"{source.horizon_text(doc['lead_hours'])} horizon\n"
            "  </Card>"
        )
    (OUTPUT / "index.mdx").write_text(index_page(cards), encoding="utf-8")

    for path in OUTPUT.rglob("*"):
        if path.is_file() and path.relative_to(OUTPUT).as_posix() not in expected:
            path.unlink()
    print(f"Wrote {len(cards)} Fern scorecards to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
