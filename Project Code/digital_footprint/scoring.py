"""Sensitivity, visibility, and PDS scoring (Mamdani visibility)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from digital_footprint.config import (
    ACCESSIBILITY_PRIVATE,
    ACCESSIBILITY_PUBLIC,
    ATTRIBUTE_TYPES,
    AUDIENCE_ACCESSIBILITY,
    DIFFICULTY_BY_MODALITY,
    DIFFICULTY_CAPTION_TEXT,
    MAX_VISIBILITY,
    RISK_BANDS,
    SENSITIVITY_WEIGHTS,
    SOURCE_ACCESSIBILITY_ALWAYS,
    SOURCE_ACCESSIBILITY_OVERRIDES,
)
from digital_footprint.display import friendly_date, preview_caption, source_ordinals
from digital_footprint.fuzzy import fuzzy_visibility
from digital_footprint.schema import normalise_instance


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
    if source in SOURCE_ACCESSIBILITY_ALWAYS:
        return SOURCE_ACCESSIBILITY_ALWAYS[source]
    if source in SOURCE_ACCESSIBILITY_OVERRIDES:
        return SOURCE_ACCESSIBILITY_OVERRIDES[source]
    return ACCESSIBILITY_PUBLIC if is_public else ACCESSIBILITY_PRIVATE


def instance_accessibility(instance: dict[str, Any], is_public: bool) -> int:
    """Return the 1–4 accessibility value for one attribute instance."""
    audience = instance.get("audience")
    if audience in AUDIENCE_ACCESSIBILITY:
        return AUDIENCE_ACCESSIBILITY[audience]
    return source_accessibility(instance["source"], is_public)


def instance_difficulty(instance: dict[str, Any]) -> float:
    """Return extraction difficulty for one instance from its modality."""
    modality = instance.get("modality", "caption")
    try:
        return DIFFICULTY_BY_MODALITY[modality]
    except KeyError as exc:
        known = ", ".join(sorted(DIFFICULTY_BY_MODALITY))
        raise KeyError(
            f"No difficulty configured for modality {modality!r}. "
            f"Known modalities: {known}"
        ) from exc


def all_owner_only(sources: set[str], is_public: bool) -> bool:
    """Return True if every listed source has owner-only accessibility (1)."""
    if not sources:
        return False
    return all(
        source_accessibility(source, is_public) == 1 for source in sources
    )


def _average_accessibility_values(values: list[float]) -> float:
    """
    Average accessibility values (paper Algorithm 1, 1–4 scale).

    1 = only the owner, 2 = friends, 3 = friends of friends, 4 = public.
    """
    if not values:
        return 1.0

    working = list(values)

    # Algorithm 1: if one source is public (4) and another is owner-only (1),
    # the span is 3 and the conflicting value is dropped before averaging.
    # TODO: verify against Algorithm 1 in the paper which value is dropped.
    if max(working) - min(working) == 3:
        min_value = min(working)
        working = [value for value in working if value != min_value]

    return sum(working) / len(working)


def compute_accessibility(sources: set[str], is_public: bool) -> float:
    """
    Average per-source accessibility (paper Algorithm 1, 1–4 scale).

    1 = only the owner, 2 = friends, 3 = friends of friends, 4 = public.
    """
    if not sources:
        return 1.0

    values = [source_accessibility(source, is_public) for source in sources]
    return _average_accessibility_values(values)


def score_visibility(
    source_count: int,
    accessibility: float,
    sources: set[str],
    is_public: bool,
    difficulty: float = DIFFICULTY_CAPTION_TEXT,
) -> dict[str, float]:
    """
    Compute visibility sub-scores and the Mamdani visibility score.

    Maps to the base paper's visibility-assessment step (Tables 3 and 4).

    Sub-scores:
        - accessibility: per-source 1–4 values, averaged (see compute_accessibility)
        - difficulty: extraction difficulty (caption text by default)
        - reliability: sigmoid of distinct source count (0–1)
        - visibility: fuzzy inference over those three inputs
    """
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


def _timestamp_sort_key(timestamp: Any) -> tuple[bool, str]:
    if timestamp is None:
        return (True, "")
    return (False, str(timestamp))


def _evidence_item(
    instance: dict[str, Any],
    accessibility: int,
) -> dict[str, Any]:
    return {
        "post_id": instance["source_post_id"],
        "attribute_type": instance["attribute_type"],
        "evidence_text": instance["evidence_text"],
        "source": instance["source"],
        "modality": instance["modality"],
        "confidence": instance["confidence"],
        "timestamp": instance["timestamp"],
        "accessibility": accessibility,
    }


def _deduped_evidence(
    type_instances: list[dict[str, Any]],
    accessibility_by_instance_id: list[int],
) -> list[dict[str, Any]]:
    items = [
        _evidence_item(instance, accessibility)
        for instance, accessibility in zip(
            type_instances, accessibility_by_instance_id
        )
    ]
    items.sort(
        key=lambda item: (
            -float(item["confidence"]),
            _timestamp_sort_key(item["timestamp"]),
        )
    )
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        key = (item["post_id"], item["evidence_text"], item["modality"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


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
    instances_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for instance in instances:
        normalised = normalise_instance(instance)
        instances_by_type[normalised["attribute_type"]].append(normalised)

    if not instances_by_type:
        return 0.0, []

    breakdown: list[dict[str, Any]] = []
    total_contribution = 0.0

    for attribute_type in sorted(instances_by_type):
        type_instances = instances_by_type[attribute_type]
        posts = {instance["source_post_id"] for instance in type_instances}
        sources = {instance["source"] for instance in type_instances}
        post_count = len(posts)
        source_count = len(sources)
        sensitivity = score_sensitivity(attribute_type)

        instance_access: list[int] = [
            instance_accessibility(instance, is_public)
            for instance in type_instances
        ]
        # All instances of one source currently share one value; if they ever
        # differ within a source, use the max.
        accessibility_by_source: dict[str, int] = {}
        for instance, access in zip(type_instances, instance_access):
            source = instance["source"]
            previous = accessibility_by_source.get(source)
            if previous is None or access > previous:
                accessibility_by_source[source] = access
        accessibility = _average_accessibility_values(
            list(accessibility_by_source.values())
        )

        difficulty = min(
            instance_difficulty(instance) for instance in type_instances
        )
        visibility_details = score_visibility(
            source_count,
            accessibility,
            sources,
            is_public,
            difficulty=difficulty,
        )
        visibility = visibility_details["visibility"]
        contribution = sensitivity * visibility
        total_contribution += contribution

        evidence = _deduped_evidence(type_instances, instance_access)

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
                "evidence": evidence,
                "posts": sorted(posts),
            }
        )

    pds = total_contribution / len(ATTRIBUTE_TYPES)
    return pds, breakdown


def compute_post_breakdown(
    instances: list[dict[str, Any]],
    breakdown: list[dict[str, Any]],
    posts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Attribute each attribute-type contribution equally across its distinct posts.

    Attribution is an equal split, so the sum over posts equals the sum of
    attribute contributions; it is for explanation, not a second score.

    When `posts` is provided, each row also gets caption_preview,
    display_date, caption_text, location_tag, source_index, and
    source_total. Preview and date stay None when the caption or timestamp
    is missing. Existing fields and CSV columns are unchanged.
    """
    post_lookup: dict[str, dict[str, Any]] = {}
    if posts:
        post_lookup = {post["post_id"]: post for post in posts}

    warning_posts = [
        post for post in (posts or []) if post.get("image_warnings")
    ]
    if not instances and not warning_posts:
        return []

    post_meta: dict[str, dict[str, Any]] = {}
    for instance in instances:
        normalised = normalise_instance(instance)
        post_id = normalised["source_post_id"]
        if post_id not in post_meta:
            post_meta[post_id] = {
                "source": normalised["source"],
                "timestamp": normalised["timestamp"],
            }

    attributed: dict[str, float] = defaultdict(float)
    attributes_by_post: dict[str, set[str]] = defaultdict(set)
    evidence_by_post: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in breakdown:
        type_posts = row.get("posts") or []
        post_count = len(type_posts)
        if post_count == 0:
            continue
        share = row["contribution"] / post_count
        attribute = row["attribute"]
        for post_id in type_posts:
            attributed[post_id] += share
            attributes_by_post[post_id].add(attribute)
        for item in row.get("evidence", []):
            evidence_by_post[item["post_id"]].append(item)

    rows: list[dict[str, Any]] = []
    for post_id, contribution in attributed.items():
        meta = post_meta.get(post_id, {"source": "unknown", "timestamp": None})
        record = post_lookup.get(post_id)
        timestamp = meta["timestamp"]
        caption_preview = None
        caption_text = None
        location_tag = None
        if record is not None:
            caption_text = record.get("caption_text")
            location_tag = record.get("location_tag")
            caption_preview = preview_caption(caption_text)
            if record.get("timestamp") is not None:
                timestamp = record.get("timestamp")
        warnings = list((record or {}).get("image_warnings") or [])
        rows.append(
            {
                "post_id": post_id,
                "source": meta["source"],
                "timestamp": meta["timestamp"],
                "attributes": sorted(attributes_by_post[post_id]),
                "evidence": evidence_by_post[post_id],
                "attributed_contribution": contribution,
                "caption_preview": caption_preview,
                "display_date": friendly_date(timestamp),
                "caption_text": caption_text,
                "location_tag": location_tag,
                "image_warnings": warnings,
            }
        )

    # Warning-only posts get a card with score 0.
    for post in warning_posts:
        post_id = post.get("post_id")
        if not post_id or post_id in attributed:
            continue
        warnings = list(post.get("image_warnings") or [])
        timestamp = post.get("timestamp")
        rows.append(
            {
                "post_id": post_id,
                "source": post.get("source", "unknown"),
                "timestamp": timestamp,
                "attributes": [],
                "evidence": [],
                "attributed_contribution": 0.0,
                "caption_preview": preview_caption(post.get("caption_text")),
                "display_date": friendly_date(timestamp),
                "caption_text": post.get("caption_text"),
                "location_tag": post.get("location_tag"),
                "image_warnings": warnings,
            }
        )

    rows.sort(
        key=lambda row: (-row["attributed_contribution"], row["post_id"])
    )
    ordinals = source_ordinals(posts, rows)
    for row in rows:
        index, total = ordinals.get(row["post_id"], (1, 1))
        row["source_index"] = index
        row["source_total"] = total
    return rows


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