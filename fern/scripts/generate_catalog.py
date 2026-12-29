# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate catalog records for the Fern React catalog component."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = ROOT / "docs" / "api"
URLS = Path(__file__).with_name("api_urls.json")
OUTPUT = ROOT / "fern" / "components" / "catalog-data.ts"

GROUPS = {
    "models_px": ("model", "Prognostic"),
    "models_dx": ("model", "Diagnostic"),
    "models_da": ("model", "Data Assimilation"),
    "datasources_analysis": ("data", "Analysis and Reanalysis"),
    "datasources_forecast": ("data", "Forecast"),
    "datasources_dataframe": ("data", "Observations"),
}
FILTERS = {
    "model": {
        "class": "class",
        "provider": "provider",
        "backend": "backend",
        "product": "product",
        "region": "region",
        "gpu": "gpu",
        "year": "year",
    },
    "data": {
        "dataclass": "data class",
        "dataset": "dataset family",
        "provider": "provider",
        "product": "product",
        "region": "region",
        "gpu": "gpu",
        "year": "year",
    },
}
LABELS = {
    "ai2": "Ai2",
    "aifs": "AIFS",
    "atmos": "Atmosphere",
    "aws": "AWS",
    "conus": "CONUS",
    "cpu": "CPU",
    "cuda": "CUDA",
    "ecmwf": "ECMWF",
    "era5": "ERA5",
    "eumetsat": "EUMETSAT",
    "gfs": "GFS",
    "gpu": "GPU",
    "hrrr": "HRRR",
    "nasa": "NASA",
    "ncar": "NCAR",
    "ncep": "NCEP",
    "nvidia": "NVIDIA",
    "noaa": "NOAA",
    "pytorch": "PyTorch",
    "precip": "Precipitation",
    "radar": "Radar",
    "sat": "Satellite",
    "s3": "S3",
}


def display_label(value: str) -> str:
    """Convert a badge value into concise display text."""
    if value in LABELS:
        return LABELS[value]
    if match := re.fullmatch(r"(\d+)gb", value):
        return f"{match.group(1)} GB"
    if value.isdigit():
        return value
    return " ".join(
        LABELS.get(part, part.capitalize())
        for part in value.replace("_", "-").split("-")
    )


def clean_summary(raw: str) -> str:
    """Convert a generated API description fragment into plain text."""
    raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    raw = re.sub(r"`([^`]+)`", r"\1", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return "Open the API reference for details."
    sentences = re.split(r"(?<=[.!?])\s+", raw)
    summary = " ".join(sentences[:2])
    return summary[:317].rstrip() + "..." if len(summary) > 320 else summary


def block_summary(block: str, badge_start: int) -> str:
    """Find the nearest prose paragraph before a class's badge metadata."""
    before = block[:badge_start]
    paragraphs = re.split(r"\n\s*\n", before)
    for paragraph in reversed(paragraphs):
        text = paragraph.strip()
        if (
            not text
            or text.startswith(("**Bases:**", "```", "<", "#", "|", "-", "*"))
            or "class earth2studio." in text
        ):
            continue
        cleaned = clean_summary(text)
        if len(cleaned) > 20:
            return cleaned
    return "Open the API reference for details."


def records() -> list[dict[str, object]]:
    """Extract one catalog record for each generated class with badges."""
    urls: dict[str, str] = json.loads(URLS.read_text(encoding="utf-8"))
    output: list[dict[str, object]] = []
    anchor_pattern = re.compile(
        r'<Anchor id="(?P<anchor>[^"]+)">\s*(?P<body>.*?)(?=<Anchor id="|\Z)',
        re.S,
    )
    class_pattern = re.compile(r"class earth2studio\.[\w.]*\.(?P<title>\w+)\(")
    badge_pattern = re.compile(r"^\*\*Badges:\*\*\s*(?P<badges>.+)$", re.M)

    for path in sorted(API.rglob("*.mdx")):
        rel = path.relative_to(API).with_suffix("").as_posix()
        base_url = urls.get(rel)
        if not base_url:
            continue
        parts = base_url.split("/")
        group_slug = parts[3] if len(parts) > 3 else ""
        assignment = GROUPS.get(group_slug)
        if not assignment:
            continue
        kind, group = assignment
        text = path.read_text(encoding="utf-8")
        for match in anchor_pattern.finditer(text):
            block = match.group("body")
            class_match = class_pattern.search(block)
            badge_match = badge_pattern.search(block)
            if not class_match or not badge_match:
                continue
            title = class_match.group("title")
            if title.startswith("_"):
                continue
            badges = re.findall(r"`([^`]+:[^`]+)`", badge_match.group("badges"))
            filters: dict[str, list[str]] = {}
            for prefix, label in FILTERS[kind].items():
                values = [
                    display_label(badge.split(":", 1)[1])
                    for badge in badges
                    if badge.startswith(prefix + ":")
                ]
                if values:
                    filters[label] = list(dict.fromkeys(values))
            if kind == "data" and filters.get("data class"):
                group = filters["data class"][0]
            chips = [group]
            for values in filters.values():
                chips.extend(values)
            output.append(
                {
                    "kind": kind,
                    "group": group,
                    "title": title,
                    "summary": block_summary(block, badge_match.start()),
                    "url": f"{base_url}#{match.group('anchor')}",
                    "chips": list(dict.fromkeys(chips))[:6],
                    "filters": filters,
                }
            )
    return sorted(
        output, key=lambda item: (str(item["kind"]), str(item["title"]).lower())
    )


def main() -> None:
    """Write the generated TypeScript data module."""
    data = records()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    OUTPUT.write_text(
        "// Generated by fern/scripts/generate_catalog.py. Do not edit by hand.\n"
        f"export const catalogRecords = {payload} as const;\n",
        encoding="utf-8",
    )
    models = sum(item["kind"] == "model" for item in data)
    sources = sum(item["kind"] == "data" for item in data)
    print(
        f"Wrote {models} models and {sources} data sources to {OUTPUT.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
