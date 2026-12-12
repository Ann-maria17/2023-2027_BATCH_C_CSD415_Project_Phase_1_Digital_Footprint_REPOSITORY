"""Equal-split post attribution from attribute contributions."""

from __future__ import annotations

import pytest

from digital_footprint.scoring import compute_pds, compute_post_breakdown


def _instance(
    attribute_type: str,
    post_id: str,
    source: str = "posts",
    evidence_text: str | None = None,
    timestamp: str | None = "2024-03-01T12:00:00",
) -> dict:
    return {
        "attribute_type": attribute_type,
        "evidence_text": evidence_text or f"{attribute_type}:{post_id}",
        "source_post_id": post_id,
        "timestamp": timestamp,
        "source": source,
    }


def test_attributed_contributions_sum_to_attribute_contributions() -> None:
    instances = [
        _instance("email", "post-a"),
        _instance("phone", "post-a"),
        _instance("email", "post-b"),
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown)
    assert sum(row["attributed_contribution"] for row in rows) == pytest.approx(
        sum(row["contribution"] for row in breakdown)
    )


def test_post_with_two_attribute_types_lists_both() -> None:
    instances = [
        _instance("email", "post-a"),
        _instance("phone", "post-a"),
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown)
    assert len(rows) == 1
    assert rows[0]["attributes"] == ["email", "phone"]


def test_evidence_items_carry_post_id_and_source() -> None:
    instances = [
        _instance("email", "post-a", source="comments", evidence_text="a@b.com"),
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown)
    assert rows[0]["post_id"] == "post-a"
    assert rows[0]["source"] == "comments"
    assert rows[0]["evidence"]
    for item in rows[0]["evidence"]:
        assert item["post_id"] == "post-a"
        assert item["source"] == "comments"


def test_posts_sorted_by_attributed_contribution_descending() -> None:
    instances = [
        _instance("email", "post-a"),
        _instance("phone", "post-b"),
        _instance("email", "post-b"),
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown)
    contributions = [row["attributed_contribution"] for row in rows]
    assert contributions == sorted(contributions, reverse=True)
    for earlier, later in zip(rows, rows[1:]):
        if earlier["attributed_contribution"] == later["attributed_contribution"]:
            assert earlier["post_id"] <= later["post_id"]


def test_empty_instances_give_empty_post_breakdown() -> None:
    assert compute_post_breakdown([], []) == []


def test_compute_post_breakdown_without_posts_leaves_preview_none() -> None:
    instances = [_instance("email", "post-a")]
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown)
    assert rows[0]["caption_preview"] is None
    assert rows[0]["post_id"] == "post-a"


def test_compute_post_breakdown_fills_preview_when_posts_given() -> None:
    instances = [_instance("email", "post-a", timestamp="2024-03-12T12:00:00")]
    posts = [
        {
            "post_id": "post-a",
            "timestamp": "2024-03-12T12:00:00",
            "caption_text": "  hello   world  " + ("word " * 40),
            "location_tag": None,
            "source": "posts",
        }
    ]
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown, posts=posts)
    preview = rows[0]["caption_preview"]
    assert preview is not None
    assert "  " not in preview
    assert preview.endswith("...")
    assert len(preview) == 123  # 120 chars plus '...'
    assert rows[0]["display_date"] == "12 Mar 2024, 12:00 pm"
    assert rows[0]["caption_text"] is not None
    assert rows[0]["source_index"] == 1
    assert rows[0]["source_total"] == 1
