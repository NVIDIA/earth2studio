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

"""Convert gallery examples (``# %%`` percent-format scripts) to Fern MDX.

Each ``examples/<section>/<name>.py`` becomes ``examples/<section>/<name>.mdx`` next to
the script; each ``README.rst`` becomes ``README.mdx``; ``examples/index.mdx`` is a
card index of every section. The sections listed in ``SECTIONS`` are converted and
published in Fern.

Script conventions handled
--------------------------
* First cell: docstring whose first line + ``====`` underline is the page title.
* ``# /// script`` (PEP 723) block: shown in a "Script dependencies" accordion.
* Comment-only cells are markdown; ``# Title`` / ``# -----`` becomes a ``##`` heading.
* Other cells are Python code blocks.
* MkDocs ``!!! note`` admonitions become Fern callouts.
* ``[text][earth2studio.x.Y]`` autorefs and legacy ``/modules/...#earth2studio.x.Y``
  links are resolved against the generated API reference in ``docs/api``.
* Python and notebook downloads plus illustrated SVG thumbnails are written under
  ``fern/assets/examples``.
* Generated API pages receive cards that link back to examples that use them.

Run ``fern/scripts/generate_api.py`` first so ``docs/api`` exists, then::

    python fern/scripts/convert_examples.py
"""

import json
import re
import shutil
import sys
import textwrap
from html import escape as html_escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_api import Resolver  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
API = ROOT / "docs" / "api"
FERN_ASSETS = ROOT / "fern" / "assets" / "examples"
DOWNLOADS = FERN_ASSETS / "downloads"
THUMBNAILS = FERN_ASSETS / "thumbnails"

SITE = "/earth2studio"
LEGACY = "https://nvidia.github.io/earth2studio/main"
GITHUB = "https://github.com/NVIDIA/earth2studio/blob/main"

# Example sections published in Fern.
SECTIONS = [
    "01_getting_started",
    "02_medium_range",
    "03_downscaling",
    "04_nowcasting",
    "05_data_assimilation",
    "06_seasonal",
    "07_misc",
    "08_extend",
]

SECTION_COLORS = {
    "01_getting_started": ("#76b900", "#1f6f4a"),
    "02_medium_range": ("#4b8fdb", "#163a70"),
    "03_downscaling": ("#a855f7", "#4c1d95"),
    "04_nowcasting": ("#06b6d4", "#155e75"),
    "05_data_assimilation": ("#f59e0b", "#92400e"),
    "06_seasonal": ("#10b981", "#065f46"),
    "07_misc": ("#64748b", "#1e293b"),
    "08_extend": ("#ec4899", "#831843"),
}

CALLOUT = {
    "note": "Note",
    "info": "Info",
    "tip": "Tip",
    "hint": "Tip",
    "example": "Info",
    "abstract": "Info",
    "warning": "Warning",
    "caution": "Warning",
    "danger": "Warning",
    "important": "Warning",
}

unresolved: list[str] = []


# --------------------------------------------------------------------------- #
# API link resolution
# --------------------------------------------------------------------------- #
def build_resolver() -> Resolver:
    if not API.exists():
        sys.exit("docs/api not found; run fern/scripts/generate_api.py first.")
    files = {}
    for mdx in API.rglob("*.mdx"):
        files[mdx] = re.findall(r'<Anchor id="([^"]+)"', mdx.read_text())
    return Resolver(files)


def api_url(resolver: Resolver, target: str) -> str | None:
    hit = resolver.find(target)
    if not hit:
        # Generated API pages do not emit anchors for modules or module-level
        # constants. Link those references to the closest documented module.
        parts = target.removeprefix("earth2studio.").split(".")
        for end in range(len(parts), 0, -1):
            rel = "/".join(parts[:end])
            if (API / f"{rel}.mdx").exists():
                return api_urls().get(rel)
        return None
    fqn, path = hit
    rel = path.relative_to(API).with_suffix("").as_posix()
    url = api_urls().get(rel)
    if not url:
        return None
    return f"{url}#{fqn.replace('.', '-')}"


_API_URLS: dict[str, str] = {}


def api_urls() -> dict[str, str]:
    """Page -> URL map written by generate_api.py (the nav groups pages like MkDocs)."""
    if not _API_URLS:
        f = Path(__file__).resolve().parent / "api_urls.json"
        if not f.exists():
            sys.exit("fern/scripts/api_urls.json not found; run generate_api.py first.")
        _API_URLS.update(json.loads(f.read_text()))
    return _API_URLS


# --------------------------------------------------------------------------- #
# Markdown -> MDX helpers
# --------------------------------------------------------------------------- #
CODESPAN = re.compile(r"(`[^`\n]*`)")
AUTOREF = re.compile(r"\[([^\]\n]+)\]\[([^\]\n]*)\]")
LEGACY_API_LINK = re.compile(
    r"\[([^\]\n]+)\]\(https://nvidia\.github\.io/earth2studio/(?:main|latest)/modules/"
    r"[^)#\s]*#([A-Za-z0-9_.]+)\)"
)
LEGACY_ANY = re.compile(
    r"\(https://nvidia\.github\.io/earth2studio/(?:main|latest)/([^)\s]*)\)"
)


_HEADING_IDS: dict[str, str] = {}


def heading_ids() -> dict[str, str]:
    """Map MkDocs custom heading ids (``## Title { #my_id }``) to Fern's heading slugs."""
    if not _HEADING_IDS:
        for md in (ROOT / "docs" / "userguide").rglob("*.md"):
            for m in re.finditer(
                r"^#+\s+(.*?)\s*\{\s*#([\w-]+)\s*\}\s*$", md.read_text(), re.M
            ):
                slug = re.sub(r"[^a-z0-9]+", "-", m.group(1).lower()).strip("-")
                _HEADING_IDS[m.group(2)] = slug
    return _HEADING_IDS


def convert_links(text: str, resolver: Resolver) -> str:
    def autoref(m: re.Match) -> str:
        label, target = m.group(1), m.group(2).strip() or m.group(1).strip("`")
        url = api_url(resolver, target)
        if not url:
            unresolved.append(target)
            return label if label.startswith("`") else f"`{label}`"
        return f"[{label}]({url})"

    def legacy_api(m: re.Match) -> str:
        label, target = m.group(1), m.group(2)
        url = api_url(resolver, target)
        if not url:
            unresolved.append(target)
            return f"[{label}]({LEGACY}/modules/)"
        return f"[{label}]({url})"

    def userguide(m: re.Match) -> str:
        page = m.group(1)
        # about/install and about/overview were promoted to top-level pages.
        page = re.sub(r"^about/(install|overview)$", r"\1", page)
        frag = (m.group(2) or "").lstrip("#")
        frag = "#" + heading_ids().get(frag, frag) if frag else ""
        return f"]({SITE}/{page}{frag})"

    text = re.sub(
        r"\]\((?:\.\./)+userguide/([^)#\s]+?)\.md(#[^)\s]*)?\)", userguide, text
    )
    text = LEGACY_API_LINK.sub(legacy_api, text)
    text = AUTOREF.sub(autoref, text)
    return text


def escape_prose(line: str) -> str:
    parts = CODESPAN.split(line)
    for i in range(0, len(parts), 2):  # even parts are outside code spans
        p = parts[i]
        p = re.sub(r"<(https?://[^>\s]+)>", r"[\1](\1)", p)
        p = p.replace("{", "\\{").replace("}", "\\}")
        p = re.sub(
            r"<(?!/?(?:Note|Info|Tip|Warning|Accordion|Card|CardGroup|Tabs|Tab)\b)",
            "&lt;",
            p,
        )
        parts[i] = p
    return "".join(parts)


def markdown_to_mdx(lines: list[str], resolver: Resolver) -> list[str]:
    """Convert a block of mkdocs-flavoured markdown lines to MDX."""
    out: list[str] = []
    i = 0
    in_fence = False
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence:
            out.append(line)
            i += 1
            continue
        # Admonition: "!!! note ["Title"]" followed by 4-space indented body.
        m = re.match(r'^!!!\s+(\w+)(?:\s+"([^"]*)")?\s*$', line)
        if m:
            kind = CALLOUT.get(m.group(1).lower(), "Note")
            title = m.group(2)
            body: list[str] = []
            i += 1
            while i < len(lines) and (
                lines[i].startswith("    ") or not lines[i].strip()
            ):
                body.append(lines[i][4:] if lines[i].startswith("    ") else "")
                i += 1
            while body and not body[-1].strip():
                body.pop()
            out += ["", f"<{kind}>", ""]
            if title:
                out += [f"**{escape_prose(title)}**", ""]
            out += markdown_to_mdx(body, resolver)
            out += ["", f"</{kind}>", ""]
            continue
        # Setext heading: "Title" underlined with ---- / ====.
        if (
            i + 1 < len(lines)
            and line.strip()
            and re.fullmatch(r"-{3,}|={3,}|~{3,}", lines[i + 1].strip() or "x")
            and not line.lstrip().startswith(("-", "*", "|"))
        ):
            level = "##" if lines[i + 1].strip()[0] in "-=" else "###"
            out += ["", f"{level} {escape_prose(line.strip())}", ""]
            i += 2
            continue
        out.append(escape_prose(convert_links(line, resolver)))
        i += 1
    return out


def tidy(lines: list[str]) -> list[str]:
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n").split("\n")


# --------------------------------------------------------------------------- #
# Script parsing
# --------------------------------------------------------------------------- #
CELL = re.compile(r"^# %%")


def split_cells(src: str) -> list[list[str]]:
    cells: list[list[str]] = []
    cur: list[str] | None = None
    for line in src.split("\n"):
        if CELL.match(line):
            if cur is not None:
                cells.append(cur)
            cur = []
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        cells.append(cur)
    return cells


def is_comment_cell(cell: list[str]) -> bool:
    body = [l for l in cell if l.strip()]
    return bool(body) and all(l.lstrip().startswith("#") for l in body)


def uncomment(cell: list[str]) -> list[str]:
    return [re.sub(r"^# ?", "", l) for l in cell]


def script_details(path: Path) -> tuple[str, list[str], list[list[str]], str | None]:
    """Return the title, introduction, cells, and PEP 723 block for a script."""
    src = path.read_text()
    cells = split_cells(src)
    if not cells:
        raise ValueError(f"{path}: no '# %%' cells")
    first = "\n".join(cells[0])
    match = re.search(r'"""(.*?)"""', first, flags=re.S)
    if not match:
        raise ValueError(f"{path}: first cell has no docstring")
    doc = match.group(1).strip("\n").split("\n")
    title = doc[0].strip()
    intro = doc[2:] if len(doc) > 1 and re.fullmatch(r"=+", doc[1].strip()) else doc[1:]
    pep_match = re.search(r"^# /// script\n(.*?)^# ///\s*$", first, flags=re.S | re.M)
    pep = "# /// script\n" + pep_match.group(1) + "# ///" if pep_match else None
    return title, intro, cells, pep


def notebook(path: Path, title: str, intro: list[str], cells: list[list[str]]) -> dict:
    """Build a lightweight notebook without executing the source script."""
    output: list[dict[str, object]] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"# {title}\n", "\n", *[line + "\n" for line in intro]],
        }
    ]
    for cell in cells[1:]:
        while cell and not cell[-1].strip():
            cell = cell[:-1]
        while cell and not cell[0].strip():
            cell = cell[1:]
        if not cell:
            continue
        if is_comment_cell(cell):
            source = [line + "\n" for line in uncomment(cell)]
            output.append({"cell_type": "markdown", "metadata": {}, "source": source})
        else:
            source = [line + "\n" for line in cell]
            output.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": source,
                }
            )
    return {
        "cells": output,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
            "source": path.relative_to(ROOT).as_posix(),
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def thumbnail_svg(title: str, section: str, section_title: str) -> str:
    """Create a compact, product-themed illustration for an example card."""
    start, end = SECTION_COLORS[section]
    lines = textwrap.wrap(title, width=30)[:2]
    title_markup = "".join(
        f'<text x="44" y="{150 + i * 36}" class="title">{html_escape(line)}</text>'
        for i, line in enumerate(lines)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 280" role="img" aria-labelledby="title desc">
  <title id="title">{html_escape(title)}</title>
  <desc id="desc">Illustration for the {html_escape(title)} Earth2Studio example.</desc>
  <defs>
    <linearGradient id="background" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="{start}"/>
      <stop offset="1" stop-color="{end}"/>
    </linearGradient>
    <radialGradient id="glow">
      <stop offset="0" stop-color="#fff" stop-opacity=".8"/>
      <stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="640" height="280" rx="22" fill="url(#background)"/>
  <circle cx="530" cy="58" r="150" fill="url(#glow)" opacity=".28"/>
  <g fill="none" stroke="#fff" stroke-opacity=".34">
    <circle cx="518" cy="90" r="50"/>
    <circle cx="518" cy="90" r="82"/>
    <path d="M390 90h256M518-38v256"/>
    <path d="M430 44c50 34 126 34 176 0M430 136c50-34 126-34 176 0"/>
  </g>
  <path d="M420 220c45-58 90-30 130-74 26-28 52-34 90-25" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" opacity=".8"/>
  <text x="44" y="58" class="eyebrow">{html_escape(section_title.upper())}</text>
  {title_markup}
  <text x="44" y="246" class="brand">EARTH2STUDIO EXAMPLE</text>
  <style>
    text {{ fill:#fff; font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }}
    .eyebrow,.brand {{ font-size:14px; font-weight:700; letter-spacing:2px; }}
    .eyebrow {{ opacity:.84; }} .brand {{ opacity:.68; }}
    .title {{ font-size:30px; font-weight:750; letter-spacing:-.4px; }}
  </style>
</svg>
"""


def write_example_assets(
    path: Path, title: str, intro: list[str], cells: list[list[str]]
) -> None:
    """Copy source downloads and generate a notebook and thumbnail."""
    section = path.parent.name
    download_dir = DOWNLOADS / section
    thumbnail_dir = THUMBNAILS / section
    download_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, download_dir / path.name)
    (download_dir / path.with_suffix(".ipynb").name).write_text(
        json.dumps(notebook(path, title, intro, cells), indent=2, ensure_ascii=False)
        + "\n"
    )
    section_title, _ = read_readme(path.parent / "README.rst")
    (thumbnail_dir / path.with_suffix(".svg").name).write_text(
        thumbnail_svg(title, section, section_title)
    )


def convert_script(path: Path, resolver: Resolver) -> str:
    title, intro, cells, pep = script_details(path)
    write_example_assets(path, title, intro, cells)

    rel = path.relative_to(ROOT).as_posix()
    section = path.parent.name
    stem = path.stem
    download_root = f"/assets/examples/downloads/{section}/{stem}"
    thumbnail = f"/assets/examples/thumbnails/{section}/{stem}.svg"
    hardware = (
        "GPU recommended"
        if re.search(
            r"\b(torch|cupy)\b|load_(?:model|default_package)", path.read_text()
        )
        else "CPU compatible"
    )
    dependency_count = (
        len(re.findall(r'^\s*#\s+"[^"]+"', pep, flags=re.M)) if pep else 0
    )
    out: list[str] = [
        "---",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"description: {json.dumps(f'Run the {title} example with Earth2Studio.', ensure_ascii=False)}",
        "---",
        "",
    ]
    out += markdown_to_mdx(intro, resolver)
    out += [
        "",
        f'<img src="{thumbnail}" alt="Illustration for the {escape_prose(title)} example" />',
        "",
        "<Info>",
        "",
        f"Source: [`{rel}`]({GITHUB}/{rel})",
        "",
        "</Info>",
        "",
        "<CardGroup cols={3}>",
        '  <Card title="Documentation Build" icon="fa-solid fa-file-code">',
        "    Source conversion; the example is not executed during the docs build.",
        "  </Card>",
        '  <Card title="Declared Dependencies" icon="fa-solid fa-boxes-stacked">',
        (
            f"    {dependency_count} inline dependencies"
            if dependency_count
            else "    Uses the project environment"
        ),
        "  </Card>",
        '  <Card title="Hardware" icon="fa-solid fa-microchip">',
        f"    {hardware}",
        "  </Card>",
        "</CardGroup>",
        "",
        '<div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", margin: "1rem 0" }}>',
        f'  <Download src="{download_root}.py">',
        '    <Button intent="primary">Download Python</Button>',
        "  </Download>",
        f'  <Download src="{download_root}.ipynb">',
        "    <Button outlined>Download Notebook</Button>",
        "  </Download>",
        "</div>",
        "",
    ]
    if pep:
        out += [
            '<Accordion title="Script dependencies">',
            "",
            "This script declares its dependencies inline ([PEP 723](https://peps.python.org/pep-0723/)), "
            "so it can be run with `uv run`.",
            "",
            "```python",
            *pep.rstrip().split("\n"),
            "```",
            "",
            "</Accordion>",
            "",
        ]

    for cell in cells[1:]:
        while cell and not cell[-1].strip():
            cell = cell[:-1]
        while cell and not cell[0].strip():
            cell = cell[1:]
        if not cell:
            continue
        if is_comment_cell(cell):
            out += [""] + markdown_to_mdx(uncomment(cell), resolver) + [""]
        else:
            out += ["", "```python", *cell, "```", ""]
    return "\n".join(tidy(out)) + "\n"


# --------------------------------------------------------------------------- #
# README.rst + index
# --------------------------------------------------------------------------- #
def read_readme(path: Path) -> tuple[str, str]:
    lines = [l for l in path.read_text().split("\n") if not l.startswith(".. _")]
    lines = [*lines]
    while lines and not lines[0].strip():
        lines.pop(0)
    title = lines[0].strip()
    body = [*lines[2:]]
    desc = " ".join(" ".join(body).split())
    return title, desc


def convert_readme(path: Path) -> str:
    title, desc = read_readme(path)
    section = path.parent.name
    cards: list[str] = []
    for script in sorted(path.parent.glob("[0-9]*.py")):
        example_title, intro, _cells, _pep = script_details(script)
        summary = next(
            (
                " ".join(paragraph.split())
                for paragraph in "\n".join(intro).split("\n\n")
                if paragraph.strip()
            ),
            f"Run the {example_title} example.",
        )
        cards.append(
            f'  <Card title="{html_escape(example_title, quote=True)}" '
            f'href="{SITE}/examples/{section}/{script.stem}" '
            f'src="/assets/examples/thumbnails/{section}/{script.stem}.svg" '
            'imagePosition="top">\n'
            f"    {escape_prose(summary)}\n"
            "  </Card>"
        )
    return (
        "---\n"
        f"title: {json.dumps(title, ensure_ascii=False)}\n"
        f"description: {json.dumps(desc, ensure_ascii=False)}\n"
        "---\n\n"
        f"{escape_prose(desc)}\n\n"
        "<CardGroup cols={2}>\n" + "\n".join(cards) + "\n</CardGroup>\n"
    )


def build_index(resolver: Resolver) -> str:
    cards = []
    for sec in sorted(p.parent.name for p in EXAMPLES.glob("*/README.rst")):
        title, desc = read_readme(EXAMPLES / sec / "README.rst")
        if sec in SECTIONS:
            href = f"{SITE}/examples/{sec}"
            extra = ""
        else:
            href = f"{LEGACY}/examples/"
            extra = " (on the legacy site)"
        first_script = next(iter(sorted((EXAMPLES / sec).glob("[0-9]*.py"))), None)
        image = (
            f' src="/assets/examples/thumbnails/{sec}/{first_script.stem}.svg" imagePosition="top"'
            if first_script
            else ""
        )
        cards.append(
            f'  <Card title="{title}" href="{href}"{image}>\n'
            f"    {escape_prose(desc)}{extra}\n"
            "  </Card>"
        )
    return (
        "---\n"
        'title: "Examples"\n'
        'description: "Explore runnable Earth2Studio workflows, models, and extension patterns."\n'
        "---\n\n"
        "Runnable examples that show how to use Earth2Studio, from a first forecast to custom "
        "models and data sources. Every example is a Python script that can be found in the "
        f"[`examples/`]({GITHUB}/examples) folder of the repository.\n\n"
        "<CardGroup cols={2}>\n" + "\n".join(cards) + "\n</CardGroup>\n"
    )


BACKREF_BEGIN = "{/* BEGIN GENERATED EXAMPLE BACKREFERENCES */}"
BACKREF_END = "{/* END GENERATED EXAMPLE BACKREFERENCES */}"


def write_api_backreferences(example_pages: list[Path]) -> int:
    """Add generated example cards to the API modules that each example uses."""
    marker = re.compile(
        r"\n*(?:<!--|\{/\*) BEGIN GENERATED EXAMPLE BACKREFERENCES "
        r"(?:-->|\*/\}).*?(?:<!--|\{/\*) END GENERATED EXAMPLE "
        r"BACKREFERENCES (?:-->|\*/\})\n*",
        re.S,
    )
    for path in API.rglob("*.mdx"):
        text = marker.sub("\n", path.read_text()).rstrip() + "\n"
        path.write_text(text)

    by_url = {url: rel for rel, url in api_urls().items()}
    backlinks: dict[str, list[tuple[str, str]]] = {}
    for page in example_pages:
        text = page.read_text()
        title_match = re.search(r'^title:\s*"([^"]+)"', text, flags=re.M)
        title = title_match.group(1) if title_match else page.stem
        href = f"{SITE}/examples/{page.parent.name}/{page.stem}"
        links = set(re.findall(r"\]\((/earth2studio/api/[^)#]+)(?:#[^)]+)?\)", text))
        for link in links:
            if rel := by_url.get(link):
                backlinks.setdefault(rel, []).append((title, href))

    updated = 0
    for rel, entries in backlinks.items():
        path = API / f"{rel}.mdx"
        if not path.exists():
            continue
        unique_entries = sorted(set(entries))
        cards = "\n".join(
            f'  <Card title="{html_escape(title, quote=True)}" '
            f'icon="fa-solid fa-flask" href="{href}">\n'
            "    Open the runnable example and its source downloads.\n"
            "  </Card>"
            for title, href in unique_entries
        )
        addition = (
            f"\n{BACKREF_BEGIN}\n\n"
            "## Examples\n\n"
            "<CardGroup cols={2}>\n"
            f"{cards}\n"
            "</CardGroup>\n\n"
            f"{BACKREF_END}\n"
        )
        path.write_text(path.read_text().rstrip() + "\n" + addition)
        updated += 1
    return updated


def main() -> None:
    resolver = build_resolver()
    shutil.rmtree(FERN_ASSETS, ignore_errors=True)
    written = []
    for sec in SECTIONS:
        d = EXAMPLES / sec
        for py in sorted(d.glob("[0-9]*.py")):
            out = py.with_suffix(".mdx")
            out.write_text(convert_script(py, resolver))
            written.append(out)
        (d / "README.mdx").write_text(convert_readme(d / "README.rst"))
        written.append(d / "README.mdx")
    idx = EXAMPLES / "index.mdx"
    idx.write_text(build_index(resolver))
    written.append(idx)
    example_pages = [
        path for path in written if path.name != "README.mdx" and path != idx
    ]
    backrefs = write_api_backreferences(example_pages)
    for w in written:
        print("wrote", w.relative_to(ROOT))
    print(f"wrote example backreferences to {backrefs} API pages")
    if unresolved:
        print("UNRESOLVED API targets:", sorted(set(unresolved)))


if __name__ == "__main__":
    main()
