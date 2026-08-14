"""Digital Footprint / Over-Sharing Risk Scorer — milestone 1."""

from digital_footprint.extraction import extract_attributes
from digital_footprint.ingestion import discover_whitelisted_files, parse_export
from digital_footprint.reporting import generate_report
from digital_footprint.scoring import compute_pds, score_sensitivity, score_visibility

__all__ = [
    "compute_pds",
    "discover_whitelisted_files",
    "extract_attributes",
    "generate_report",
    "parse_export",
    "score_sensitivity",
    "score_visibility",
]
