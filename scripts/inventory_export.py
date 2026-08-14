#!/usr/bin/env python3
"""
Walk an Instagram HTML export and list every .html file found.

Private chats are out of scope: paths containing messages/ or inbox/
(case-insensitive) are never listed, read, or traversed for content.

Usage:
    python3 scripts/inventory_export.py --export-dir /path/to/export
"""

from __future__ import annotations

import argparse
from pathlib import Path

EXCLUDED_PATH_MARKERS = ("messages/", "inbox/")


def is_excluded(relative_path: str) -> bool:
    """Return True if the path is under messages/ or inbox/."""
    normalized = relative_path.replace("\\", "/").lower()
    return any(marker in normalized for marker in EXCLUDED_PATH_MARKERS)


def inventory_html_files(export_dir: Path) -> list[Path]:
    """
    Return all .html files under export_dir, excluding messages/ and inbox/.
    """
    export_dir = export_dir.resolve()
    if not export_dir.is_dir():
        raise FileNotFoundError(f"Export directory not found: {export_dir}")

    found: list[Path] = []
    for path in sorted(export_dir.rglob("*.html")):
        relative = path.relative_to(export_dir).as_posix()
        if is_excluded(relative):
            continue
        found.append(path)

    return found


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "List .html files in an Instagram export folder "
            "(excludes messages/ and inbox/)"
        )
    )
    parser.add_argument(
        "--export-dir",
        required=True,
        type=Path,
        help="Path to the unzipped Instagram export root folder",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    export_dir = args.export_dir

    files = inventory_html_files(export_dir)

    print(f"Export root: {export_dir.resolve()}")
    print(f"Excluded: any path containing {', '.join(EXCLUDED_PATH_MARKERS)}")
    print(f"HTML files found: {len(files)}\n")

    if not files:
        print("(none)")
        return 0

    for path in files:
        print(path.relative_to(export_dir.resolve()).as_posix())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
