"""Per-type difficulty is the easiest (minimum) instance modality."""

from __future__ import annotations

import pytest

from digital_footprint.scoring import compute_pds, instance_difficulty


def _instance(modality: str, post_id: str = "post-1") -> dict:
    return {
        "attribute_type": "email",
        "evidence_text": "a@b.com",
        "source_post_id": post_id,
        "timestamp": None,
        "source": "posts",
        "modality": modality,
        "confidence": 1.0,
    }


def test_min_difficulty_per_type_uses_easiest_modality(monkeypatch: object) -> None:
    monkeypatch.setattr(
        "digital_footprint.scoring.DIFFICULTY_BY_MODALITY",
        {"caption": 1.0, "ocr": 0.4},
    )
    instances = [_instance("caption"), _instance("ocr", post_id="post-2")]
    _, breakdown = compute_pds(instances, is_public=True)
    assert breakdown[0]["difficulty"] == 0.4


def test_unknown_modality_raises_clear_error() -> None:
    with pytest.raises(KeyError, match="No difficulty configured for modality"):
        instance_difficulty(_instance("telepathy"))
