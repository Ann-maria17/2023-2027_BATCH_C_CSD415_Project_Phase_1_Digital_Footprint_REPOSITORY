"""Report generation: console table and CSV export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def generate_report(
    pds: float,
    breakdown: list[dict[str, Any]],
    normalised: float,
    band: str,
    output_dir: str | Path = "output",
    post_rows: list | None = None,
    write_evidence: bool = True,
    write_preview: bool = True,
) -> Path:
    """
    Print a ranked attribute breakdown and export results to CSV.

    Maps to the base paper's reporting / interpretation step for the viva:
    shows how each attribute type contributes to the overall PDS.

    When post_rows is omitted, the console table and existing CSVs are
    unchanged. pds_evidence.csv contains raw sensitive strings; callers may
    set write_evidence=False to skip it. Caption previews can be blanked
    with write_preview=False.

    Returns:
        Path to the written breakdown CSV file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    display_cols = [
        "attribute",
        "sensitivity",
        "visibility",
        "contribution",
        "accessibility",
        "source_count",
        "reliability",
    ]
    if breakdown:
        df = pd.DataFrame(breakdown)
        table = df[display_cols].sort_values("contribution", ascending=False)
    else:
        table = pd.DataFrame(columns=display_cols)

    print("\n=== Personal Data Exposure Breakdown ===")
    if table.empty:
        print("No attributes detected in the export.")
    else:
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nOverall PDS (paper formula): {pds:.4f}")
    print(f"Normalised score (0-1): {normalised:.4f} ({band})")

    csv_path = output_dir / "pds_breakdown.csv"
    export_df = table if not table.empty else pd.DataFrame(columns=table.columns)
    export_df.to_csv(csv_path, index=False)
    print(f"\nCSV exported to: {csv_path}")

    summary_path = output_dir / "pds_summary.csv"
    pd.DataFrame(
        [
            {
                "pds_raw": pds,
                "pds_normalized": normalised,
                "band": band,
            }
        ]
    ).to_csv(summary_path, index=False)
    print(f"Summary CSV exported to: {summary_path}")

    if post_rows is not None:
        post_cols = [
            "post_id",
            "source",
            "attributes",
            "attributed_contribution",
            "display_date",
            "caption_preview",
        ]
        posts_df = pd.DataFrame(
            [
                {
                    "post_id": row["post_id"],
                    "source": row["source"],
                    "attributes": row["attributes"],
                    "attributed_contribution": row["attributed_contribution"],
                    "display_date": row.get("display_date"),
                    "caption_preview": (
                        row.get("caption_preview") if write_preview else ""
                    ),
                }
                for row in post_rows
            ],
            columns=post_cols,
        )
        posts_table = posts_df.head(10)

        print("\n=== Posts contributing most to exposure ===")
        if posts_table.empty:
            print("No posts contributed to the score.")
        else:
            print(
                posts_table.to_string(
                    index=False, float_format=lambda x: f"{x:.4f}"
                )
            )

        posts_csv = output_dir / "pds_posts.csv"
        posts_df.to_csv(posts_csv, index=False)
        print(f"Posts CSV exported to: {posts_csv}")

        if write_evidence:
            evidence_cols = [
                "attribute",
                "post_id",
                "source",
                "modality",
                "confidence",
                "evidence_text",
                "timestamp",
                "accessibility",
            ]
            evidence_rows: list[dict[str, Any]] = []
            for row in breakdown:
                for item in row.get("evidence", []):
                    evidence_rows.append(
                        {
                            "attribute": row["attribute"],
                            "post_id": item["post_id"],
                            "source": item["source"],
                            "modality": item["modality"],
                            "confidence": item["confidence"],
                            "evidence_text": item["evidence_text"],
                            "timestamp": item["timestamp"],
                            "accessibility": item["accessibility"],
                        }
                    )
            evidence_df = (
                pd.DataFrame(evidence_rows, columns=evidence_cols)
                if evidence_rows
                else pd.DataFrame(columns=evidence_cols)
            )
            evidence_csv = output_dir / "pds_evidence.csv"
            evidence_df.to_csv(evidence_csv, index=False)
            print(f"Evidence CSV exported to: {evidence_csv}")

    return csv_path
