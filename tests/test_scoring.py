"""Paper PDS formula, 0-1 normalisation, and risk bands."""

from __future__ import annotations

import pytest

from digital_footprint.config import ATTRIBUTE_TYPES, MAX_VISIBILITY, SENSITIVITY_WEIGHTS
from digital_footprint.scoring import compute_pds, normalise_pds, risk_band


def test_empty_instances_zero_pds_and_normalised() -> None:
    pds, breakdown = compute_pds([], is_public=True)
    assert pds == 0.0
    assert breakdown == []
    assert normalise_pds(breakdown) == 0.0


def test_all_types_at_max_visibility_normalises_to_one() -> None:
    breakdown = [
        {
            "attribute": attribute_type,
            "sensitivity": weight,
            "visibility": MAX_VISIBILITY,
            "contribution": weight * MAX_VISIBILITY,
        }
        for attribute_type, weight in SENSITIVITY_WEIGHTS.items()
    ]
    assert normalise_pds(breakdown) == pytest.approx(1.0)


def test_single_attribute_raw_pds_divides_by_m() -> None:
    instances = [
        {
            "attribute_type": "email",
            "evidence_text": "a@b.com",
            "source_post_id": "post-1",
            "timestamp": None,
            "source": "posts",
        }
    ]
    pds, breakdown = compute_pds(instances, is_public=True)
    assert len(breakdown) == 1
    expected = (
        breakdown[0]["sensitivity"]
        * breakdown[0]["visibility"]
        / len(ATTRIBUTE_TYPES)
    )
    assert pds == pytest.approx(expected)


def test_normalised_always_in_unit_interval() -> None:
    assert 0.0 <= normalise_pds([]) <= 1.0
    _, breakdown = compute_pds(
        [
            {
                "attribute_type": "phone",
                "evidence_text": "555-123-4567",
                "source_post_id": "post-1",
                "timestamp": None,
                "source": "posts",
            }
        ],
        is_public=True,
    )
    normalised = normalise_pds(breakdown)
    assert 0.0 <= normalised <= 1.0
    assert risk_band(0.0) == "low"
