"""Per-instance accessibility, including optional audience overrides."""

from __future__ import annotations

import pytest

from digital_footprint.scoring import (
    compute_accessibility,
    compute_pds,
    instance_accessibility,
    source_accessibility,
)


def _instance(
    *,
    audience: str | None = None,
    source: str = "posts",
    attribute_type: str = "email",
    post_id: str = "post-1",
) -> dict:
    return {
        "attribute_type": attribute_type,
        "evidence_text": "a@b.com",
        "source_post_id": post_id,
        "timestamp": None,
        "source": source,
        "audience": audience,
    }


def test_close_friends_uses_audience_override(monkeypatch: object) -> None:
    monkeypatch.setattr(
        "digital_footprint.scoring.AUDIENCE_ACCESSIBILITY",
        {"close_friends": 2},
    )
    close_friends = _instance(audience="close_friends")
    ordinary = _instance()
    assert instance_accessibility(close_friends, is_public=True) == 2
    assert instance_accessibility(ordinary, is_public=True) == source_accessibility(
        "posts", is_public=True
    )


@pytest.mark.parametrize(
    ("source", "is_public", "expected"),
    [
        ("posts", True, 4),
        ("posts", False, 2),
        ("profile_photos", True, 4),
        ("profile_photos", False, 2),
        ("stories", True, 4),
        ("stories", False, 2),
        ("comments", True, 4),
        ("comments", False, 4),
    ],
)
def test_accessibility_per_source_and_visibility(
    source: str, is_public: bool, expected: int
) -> None:
    assert source_accessibility(source, is_public) == expected
    instance = _instance(source=source)
    assert instance_accessibility(instance, is_public) == expected


def test_close_friends_story_is_2_for_public_and_private() -> None:
    close_friends = _instance(source="stories", audience="close_friends")
    ordinary = _instance(source="stories")
    assert instance_accessibility(close_friends, is_public=True) == 2
    assert instance_accessibility(close_friends, is_public=False) == 2
    assert instance_accessibility(ordinary, is_public=True) == 4
    assert instance_accessibility(ordinary, is_public=False) == 2


def test_comments_stay_4_in_private_pds() -> None:
    instance = _instance(source="comments", post_id="comment-1")
    _, breakdown = compute_pds([instance], is_public=False)
    assert breakdown[0]["accessibility"] == 4


def test_averaging_matches_source_level_when_no_audience_set() -> None:
    instances = [
        _instance(source="posts", post_id="post-1"),
        _instance(source="comments", post_id="post-2"),
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    expected = compute_accessibility({"posts", "comments"}, is_public=True)
    assert breakdown[0]["accessibility"] == expected
