"""CLI entry point for the Over-Sharing Risk Scorer."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from digital_footprint import (
    compute_pds,
    extract_attributes,
    generate_report,
    parse_export,
)
from digital_footprint.ingestion import discover_whitelisted_files
from digital_footprint.scoring import compute_post_breakdown, normalise_pds, risk_band


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Digital Footprint / Over-Sharing Risk Scorer "
            "(milestone 1 — caption text only)"
        )
    )
    parser.add_argument(
        "--export-dir",
        required=True,
        type=Path,
        help="Path to Instagram 'Download Your Information' export folder",
    )
    parser.add_argument(
        "--public",
        dest="is_public",
        action="store_true",
        default=True,
        help="Account/posts treated as public (accessibility=5) [default]",
    )
    parser.add_argument(
        "--private",
        dest="is_public",
        action="store_false",
        help="Account/posts treated as private (accessibility=2)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for CSV export (default: output/)",
    )
    parser.add_argument(
        "--no-evidence",
        action="store_true",
        help=(
            "Do not write output/pds_evidence.csv; that file contains the "
            "user's raw sensitive strings (emails, phone numbers)"
        ),
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help=(
            "Blank caption_preview in output/pds_posts.csv; previews contain "
            "the user's own captions"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    is_public = args.is_public

    print(f"Export directory: {args.export_dir}")
    print("Whitelisted files discovered:")
    for relative_path, resolved in discover_whitelisted_files(args.export_dir).items():
        status = str(resolved) if resolved else "(not present)"
        print(f"  - {relative_path}: {status}")

    posts = parse_export(args.export_dir)
    print(f"\nParsed {len(posts)} post record(s) from whitelisted HTML sources")

    instances = extract_attributes(posts)
    print(f"Extracted {len(instances)} attribute instance(s)")
    source_counts = Counter(instance["source"] for instance in instances)
    print("Attribute instances per source:")
    for source, count in source_counts.items():
        print(f"  - {source}: {count}")

    pds, breakdown = compute_pds(instances, is_public=is_public)
    normalised = normalise_pds(breakdown)
    band = risk_band(normalised)
    post_rows = compute_post_breakdown(instances, breakdown, posts=posts)
    generate_report(
        pds,
        breakdown,
        normalised,
        band,
        output_dir=args.output_dir,
        post_rows=post_rows,
        write_evidence=not args.no_evidence,
        write_preview=not args.no_preview,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
