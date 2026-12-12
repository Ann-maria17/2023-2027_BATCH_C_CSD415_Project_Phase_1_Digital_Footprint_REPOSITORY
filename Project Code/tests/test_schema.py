"""Instance schema validation and normalisation."""

from __future__ import annotations

import pytest

from digital_footprint.schema import normalise_instance, validate_instance


def _good_instance(**overrides: object) -> dict:
    instance: dict = {
        "attribute_type": "email",
        "evidence_text": "a@b.com",
        "source_post_id": "post-1",
        "timestamp": "2024-03-01T12:00:00",
        "source": "posts",
        "modality": "caption",
        "confidence": 1.0,
    }
    instance.update(overrides)
    return instance


def test_validate_instance_accepts_good_instances() -> None:
    validate_instance(_good_instance())
    validate_instance(
        {
            "attribute_type": "phone",
            "evidence_text": "555-123-4567",
            "source_post_id": "post-2",
            "timestamp": None,
            "source": "comments",
        }
    )


def test_validate_instance_rejects_unknown_modality() -> None:
    with pytest.raises(ValueError):
        validate_instance(_good_instance(modality="telepathy"))


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_validate_instance_rejects_confidence_outside_unit_interval(
    confidence: float,
) -> None:
    with pytest.raises(ValueError):
        validate_instance(_good_instance(confidence=confidence))


def test_normalise_instance_fills_defaults_and_does_not_mutate() -> None:
    original = {
        "attribute_type": "email",
        "evidence_text": "a@b.com",
        "source_post_id": "post-1",
        "timestamp": None,
        "source": "posts",
    }
    snapshot = dict(original)
    normalised = normalise_instance(original)
    assert original == snapshot
    assert normalised is not original
    assert normalised["modality"] == "caption"
    assert normalised["confidence"] == 1.0
    assert normalised["attribute_type"] == "email"
