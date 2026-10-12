"""Reliability sigmoid and owner-only visibility rule."""

from __future__ import annotations

import pytest

from digital_footprint.config import SOURCE_ACCESSIBILITY_OVERRIDES
from digital_footprint.scoring import (
    all_owner_only,
    reliability_from_sources,
    score_visibility,
)


@pytest.mark.parametrize(
    ("source_count", "expected"),
    [
        (0, 0.0),
        (1, 0.462),
        (2, 0.762),
        (3, 0.905),
        (4, 0.964),
    ],
)
def test_reliability_from_sources(source_count: int, expected: float) -> None:
    assert reliability_from_sources(source_count) == pytest.approx(expected, abs=1e-3)


def test_owner_only_rule_zeros_reliability_and_visibility() -> None:
    SOURCE_ACCESSIBILITY_OVERRIDES["stories"] = 1
    try:
        sources = {"stories"}
        assert all_owner_only(sources, is_public=True)
        details = score_visibility(
            source_count=1,
            accessibility=1.0,
            sources=sources,
            is_public=True,
        )
        assert details["reliability"] == 0.0
        assert details["visibility"] == 0.0
    finally:
        SOURCE_ACCESSIBILITY_OVERRIDES.pop("stories", None)


def test_owner_only_rule_does_not_apply_to_public_sources() -> None:
    sources = {"posts"}
    assert not all_owner_only(sources, is_public=True)
    details = score_visibility(
        source_count=1,
        accessibility=4.0,
        sources=sources,
        is_public=True,
    )
    assert details["reliability"] == pytest.approx(0.462, abs=1e-3)
    assert details["visibility"] != 0.0
