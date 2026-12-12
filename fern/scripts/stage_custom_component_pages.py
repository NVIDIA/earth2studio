# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage MDX pages with custom components inside the Fern project root."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "fern" / "content"
PAGES = {
    ROOT
    / "docs"
    / "index.mdx": (
        OUTPUT / "index.mdx",
        "@/components/InstallSelector",
        "../components/InstallSelector",
    ),
    ROOT
    / "docs"
    / "userguide"
    / "about"
    / "install.mdx": (
        OUTPUT / "install.mdx",
        "@/components/InstallSelector",
        "../components/InstallSelector",
    ),
    ROOT
    / "docs"
    / "userguide"
    / "about"
    / "catalog.mdx": (
        OUTPUT / "catalog.mdx",
        "@/components/Catalog",
        "../components/Catalog",
    ),
}


def main() -> None:
    """Copy component-bearing pages and rewrite imports for Fern bundling."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for source, (destination, source_import, staged_import) in PAGES.items():
        content = source.read_text(encoding="utf-8")
        if content.count(source_import) != 1:
            raise ValueError(
                f"Expected one {source_import!r} import in {source.relative_to(ROOT)}"
            )
        destination.write_text(
            content.replace(source_import, staged_import),
            encoding="utf-8",
        )
        print(f"Staged {source.relative_to(ROOT)} as {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
