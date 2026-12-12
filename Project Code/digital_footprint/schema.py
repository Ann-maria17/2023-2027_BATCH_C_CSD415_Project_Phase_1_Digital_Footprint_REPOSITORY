"""Typed instance records and validation for extracted attributes."""

from __future__ import annotations

from typing import Any, TypedDict

from digital_footprint.config import MODALITIES

REQUIRED_INSTANCE_KEYS = (
    "attribute_type",
    "evidence_text",
    "source_post_id",
    "timestamp",
    "source",
)


class AttributeInstance(TypedDict, total=False):
    attribute_type: str
    evidence_text: str
    source_post_id: str
    timestamp: Any
    source: str
    modality: str
    confidence: float
    audience: str | None


def normalise_instance(instance: dict[str, Any]) -> AttributeInstance:
    """
    Return a new instance dict with default modality and confidence filled in.

    Old-style records without modality/confidence are treated as caption / 1.0.
    The input dict is never mutated.
    """
    normalised: dict[str, Any] = dict(instance)
    normalised.setdefault("modality", "caption")
    normalised.setdefault("confidence", 1.0)
    return normalised  # type: ignore[return-value]


def validate_instance(instance: dict[str, Any]) -> None:
    """
    Raise ValueError if a required key is missing or a field is out of range.

    Missing modality/confidence are accepted: they normalise to caption / 1.0.
    """
    for key in REQUIRED_INSTANCE_KEYS:
        if key not in instance:
            raise ValueError(f"Missing required instance key: {key!r}")

    normalised = normalise_instance(instance)
    modality = normalised["modality"]
    if modality not in MODALITIES:
        raise ValueError(
            f"Unknown modality {modality!r}; expected one of {MODALITIES}"
        )

    confidence = normalised["confidence"]
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Instance confidence must be a number in [0, 1], got {confidence!r}"
        ) from exc
    if confidence_value < 0.0 or confidence_value > 1.0:
        raise ValueError(
            f"Instance confidence must be in [0, 1], got {confidence_value}"
        )
