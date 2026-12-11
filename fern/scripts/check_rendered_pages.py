# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail when Fern preview pages contain hidden MDX rendering errors."""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request

PAGES = {
    "/earth2studio": "Choose Your Installation",
    "/earth2studio/0.20.0/install": "Install command selector",
    "/earth2studio/0.20.0/catalog": "Earth2Studio catalog",
}
ERROR_MARKERS = ("mdx-error", "MDX compilation error", "Build failed with")


def fetch(url: str) -> str:
    """Fetch a rendered page from the local Fern preview."""
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read().decode("utf-8", errors="replace")


def wait_until_ready(base_url: str, timeout: int) -> None:
    """Wait for the Fern preview server to accept requests."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            fetch(base_url)
            return
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    raise TimeoutError(f"Fern preview did not become ready within {timeout} seconds")


def main() -> None:
    """Check custom-component pages for compilation and rendering failures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:3333")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    wait_until_ready(f"{base_url}{next(iter(PAGES))}", args.timeout)
    failures: list[str] = []
    for path, expected in PAGES.items():
        url = f"{base_url}{path}"
        try:
            page = fetch(url)
        except (OSError, urllib.error.URLError) as exc:
            failures.append(f"{path}: request failed: {exc}")
            continue
        markers = [marker for marker in ERROR_MARKERS if marker in page]
        if markers:
            failures.append(
                f"{path}: rendered Fern error markers: {', '.join(markers)}"
            )
        elif expected not in page:
            failures.append(f"{path}: missing expected component output: {expected!r}")
        else:
            print(f"Rendered {path} without MDX errors")

    if failures:
        raise RuntimeError("\n".join(failures))


if __name__ == "__main__":
    main()
