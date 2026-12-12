"""Per-instance accessibility, including optional audience overrides."""

from __future__ import annotations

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


def test_averaging_matches_source_level_when_no_audience_set() -> None:
    instances = [
        _instance(source="posts", post_id="post-1"),
        _instance(source="comments", post_id="post-2"),
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    expected = compute_accessibility({"posts", "comments"}, is_public=True)
    assert breakdown[0]["accessibility"] == expected
