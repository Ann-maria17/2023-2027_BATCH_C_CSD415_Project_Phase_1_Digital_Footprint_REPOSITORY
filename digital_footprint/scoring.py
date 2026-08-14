"""Sensitivity, visibility, and PDS scoring (milestone 1 — no fuzzy logic)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from digital_footprint.config import (
    ACCESSIBILITY_PRIVATE,
    ACCESSIBILITY_PUBLIC,
    DIFFICULTY_CAPTION_TEXT,
    SENSITIVITY_WEIGHTS,
    VISIBILITY_BLEND_WEIGHTS,
)


def _reliability_from_post_count(post_count: int) -> float:
    """Map corroborating post count to a 1–5 reliability sub-score."""
    if post_count <= 0:
        return 1.0
    if post_count == 1:
        return 1.0
    if post_count == 2:
        return 2.0
    if post_count == 3:
        return 3.0
    return 5.0


def score_sensitivity(attribute_type: str) -> float:
    """
    Look up the fixed sensitivity weight for an attribute type.

    Maps to the base paper's sensitivity-assignment step (Table 2 weights).
    """
    if attribute_type not in SENSITIVITY_WEIGHTS:
        raise KeyError(
            f"No sensitivity weight configured for attribute type: {attribute_type!r}"
        )
    return SENSITIVITY_WEIGHTS[attribute_type]


def score_visibility(
    post_count: int,
    is_public: bool,
) -> dict[str, float]:
    """
    Compute visibility sub-scores and the blended visibility score.

    Maps to the base paper's visibility-assessment step (simplified for
    milestone 1 — weighted average instead of fuzzy inference).

    Sub-scores:
        - accessibility: 5 (public) or 2 (private)
        - difficulty: fixed low value for caption text extraction
        - reliability: scaled by corroborating post count for the attribute type
    """
    accessibility = ACCESSIBILITY_PUBLIC if is_public else ACCESSIBILITY_PRIVATE
    difficulty = DIFFICULTY_CAPTION_TEXT
    reliability = _reliability_from_post_count(post_count)

    visibility = (
        VISIBILITY_BLEND_WEIGHTS["accessibility"] * accessibility
        + VISIBILITY_BLEND_WEIGHTS["difficulty"] * difficulty
        + VISIBILITY_BLEND_WEIGHTS["reliability"] * reliability
    )

    return {
        "accessibility": accessibility,
        "difficulty": difficulty,
        "reliability": reliability,
        "visibility": visibility,
    }


def compute_pds(
    instances: list[dict[str, Any]],
    is_public: bool,
) -> tuple[float, list[dict[str, Any]]]:
    """
    Compute the overall Personal Data Score (PDS) and per-attribute breakdown.

    Maps to the base paper's risk-aggregation step:

        PDS = sum(sensitivity_i * visibility_i) / N

    where N is the count of unique attribute types with at least one hit (A).

    Returns:
        (overall_pds, breakdown_rows) where each breakdown row contains
        attribute, sensitivity, visibility, contribution, post_count, and
        sub-score details.
    """
    posts_by_type: dict[str, set[str]] = defaultdict(set)
    for instance in instances:
        attribute_type = instance["attribute_type"]
        posts_by_type[attribute_type].add(instance["source_post_id"])

    if not posts_by_type:
        return 0.0, []

    breakdown: list[dict[str, Any]] = []
    total_contribution = 0.0

    for attribute_type in sorted(posts_by_type):
        post_count = len(posts_by_type[attribute_type])
        sensitivity = score_sensitivity(attribute_type)
        visibility_details = score_visibility(post_count, is_public=is_public)
        visibility = visibility_details["visibility"]
        contribution = sensitivity * visibility
        total_contribution += contribution

        breakdown.append(
            {
                "attribute": attribute_type,
                "sensitivity": sensitivity,
                "visibility": visibility,
                "contribution": contribution,
                "post_count": post_count,
                **visibility_details,
            }
        )

    pds = total_contribution / len(posts_by_type)
    return pds, breakdown
