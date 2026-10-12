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
) -> Path:
    """
    Print a ranked attribute breakdown and export results to CSV.

    Maps to the base paper's reporting / interpretation step for the viva:
    shows how each attribute type contributes to the overall PDS.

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

    return csv_path
