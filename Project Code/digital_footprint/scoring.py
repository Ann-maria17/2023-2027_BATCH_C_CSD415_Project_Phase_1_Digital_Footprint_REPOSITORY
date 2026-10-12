"""Sensitivity, visibility, and PDS scoring (Mamdani visibility)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from digital_footprint.config import (
    ACCESSIBILITY_PRIVATE,
    ACCESSIBILITY_PUBLIC,
    ATTRIBUTE_TYPES,
    DIFFICULTY_CAPTION_TEXT,
    MAX_VISIBILITY,
    RISK_BANDS,
    SENSITIVITY_WEIGHTS,
    SOURCE_ACCESSIBILITY_OVERRIDES,
)
from digital_footprint.fuzzy import fuzzy_visibility


def reliability_from_sources(source_count: int) -> float:
    """Sigmoid reliability from distinct source count: 2 / (1 + e^{-s}) - 1."""
    return 2.0 / (1.0 + math.exp(-source_count)) - 1.0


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


def source_accessibility(source: str, is_public: bool) -> int:
    """Return the 1–4 accessibility value for one export source."""
    if source in SOURCE_ACCESSIBILITY_OVERRIDES:
        return SOURCE_ACCESSIBILITY_OVERRIDES[source]
    return ACCESSIBILITY_PUBLIC if is_public else ACCESSIBILITY_PRIVATE


def all_owner_only(sources: set[str], is_public: bool) -> bool:
    """Return True if every listed source has owner-only accessibility (1)."""
    if not sources:
        return False
    return all(
        source_accessibility(source, is_public) == 1 for source in sources
    )


def compute_accessibility(sources: set[str], is_public: bool) -> float:
    """
    Average per-source accessibility (paper Algorithm 1, 1–4 scale).

    1 = only the owner, 2 = friends, 3 = friends of friends, 4 = public.
    """
    if not sources:
        return 1.0

    values = [source_accessibility(source, is_public) for source in sources]

    # Algorithm 1: if one source is public (4) and another is owner-only (1),
    # the span is 3 and the conflicting value is dropped before averaging.
    # TODO: verify against Algorithm 1 in the paper which value is dropped.
    if max(values) - min(values) == 3:
        min_value = min(values)
        values = [value for value in values if value != min_value]

    return sum(values) / len(values)


def score_visibility(
    source_count: int,
    accessibility: float,
    sources: set[str],
    is_public: bool,
) -> dict[str, float]:
    """
    Compute visibility sub-scores and the Mamdani visibility score.

    Maps to the base paper's visibility-assessment step (Tables 3 and 4).

    Sub-scores:
        - accessibility: per-source 1–4 values, averaged (see compute_accessibility)
        - difficulty: fixed low value for caption text extraction
        - reliability: sigmoid of distinct source count (0–1)
        - visibility: fuzzy inference over those three inputs
    """
    difficulty = DIFFICULTY_CAPTION_TEXT
    if all_owner_only(sources, is_public):
        return {
            "accessibility": accessibility,
            "difficulty": difficulty,
            "reliability": 0.0,
            "visibility": 0.0,
        }

    reliability = reliability_from_sources(source_count)
    visibility = fuzzy_visibility(accessibility, difficulty, reliability)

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

        PDS = sum(sensitivity_i * visibility_i) / m

    where m is len(ATTRIBUTE_TYPES). Undetected types count as 0.

    Returns:
        (overall_pds, breakdown_rows) where each breakdown row contains
        attribute, sensitivity, visibility, contribution, post_count,
        source_count, sources, accessibility, reliability, and other
        sub-score details.
    """
    posts_by_type: dict[str, set[str]] = defaultdict(set)
    sources_by_type: dict[str, set[str]] = defaultdict(set)
    for instance in instances:
        attribute_type = instance["attribute_type"]
        posts_by_type[attribute_type].add(instance["source_post_id"])
        sources_by_type[attribute_type].add(instance["source"])

    if not posts_by_type:
        return 0.0, []

    breakdown: list[dict[str, Any]] = []
    total_contribution = 0.0

    for attribute_type in sorted(posts_by_type):
        post_count = len(posts_by_type[attribute_type])
        sources = sources_by_type[attribute_type]
        source_count = len(sources)
        sensitivity = score_sensitivity(attribute_type)
        accessibility = compute_accessibility(sources, is_public=is_public)
        visibility_details = score_visibility(
            source_count, accessibility, sources, is_public
        )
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
                "source_count": source_count,
                "sources": sorted(sources),
                "accessibility": accessibility,
                "reliability": visibility_details["reliability"],
                **visibility_details,
            }
        )

    pds = total_contribution / len(ATTRIBUTE_TYPES)
    return pds, breakdown


def normalise_pds(breakdown: list[dict[str, Any]]) -> float:
    """Map paper PDS contributions onto [0, 1] using max visibility of 8."""
    if not breakdown:
        return 0.0
    total = sum(row["contribution"] for row in breakdown)
    denominator = MAX_VISIBILITY * sum(SENSITIVITY_WEIGHTS.values())
    return total / denominator


def risk_band(normalised: float) -> str:
    """Return low / moderate / high from the provisional RISK_BANDS cutoffs."""
    low_cut, moderate_cut = RISK_BANDS
    if normalised < low_cut:
        return "low"
    if normalised < moderate_cut:
        return "moderate"
    return "high"
