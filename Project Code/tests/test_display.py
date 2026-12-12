"""Plain-language labels, masking, dates, and preview highlighting."""

from __future__ import annotations

import html
from datetime import datetime, timezone

from digital_footprint.display import (
    ATTRIBUTE_LABELS,
    SOURCE_LABELS,
    also_found_line,
    caption_snippet_html,
    exposure_label,
    friendly_date,
    highlight_preview,
    mask_evidence,
    mask_text,
    headline_attributes,
    post_headline,
    post_title,
    post_urgency,
    sensitivity_label,
    where_to_find,
)


def test_attribute_and_source_labels() -> None:
    assert ATTRIBUTE_LABELS["email"] == "Email address"
    assert ATTRIBUTE_LABELS["gpe_loc"] == "Place names"
    assert ATTRIBUTE_LABELS["political"] == "Political views"
    assert SOURCE_LABELS["posts"] == "Post"
    assert SOURCE_LABELS["profile_photos"] == "Profile photo"
    assert SOURCE_LABELS["stories"] == "Story"
    assert SOURCE_LABELS["comments"] == "Comment"


def test_sensitivity_label_boundaries() -> None:
    assert sensitivity_label(0.39) == "Low"
    assert sensitivity_label(0.4) == "Medium"
    assert sensitivity_label(0.69) == "Medium"
    assert sensitivity_label(0.7) == "High"


def test_exposure_label_levels() -> None:
    assert exposure_label(1) == "Only you"
    assert exposure_label(2) == "Friends only"
    assert exposure_label(3) == "Friends of friends"
    assert exposure_label(4) == "Anyone can see it"


def test_mask_evidence_email_and_phone() -> None:
    assert mask_evidence("email", "alex.doe@example.com") == "al***@example.com"
    masked = mask_evidence("phone", "+91 90000 00000")
    digits = [char for char in masked if char.isdigit()]
    original_digits = [char for char in "+91 90000 00000" if char.isdigit()]
    assert digits[0] == original_digits[0]
    assert digits[1] == original_digits[1]
    assert digits[-2:] == original_digits[-2:]
    assert "*" in masked
    assert mask_evidence("relationship", "girlfriend") == "girlfriend"


def test_mask_text_rewrites_email_and_phone_in_prose() -> None:
    text = "email me at alex.doe@example.com or +91 90000 00000 later"
    masked = mask_text(text)
    assert "alex.doe@example.com" not in masked
    assert "al***@example.com" in masked
    assert "+91 90000 00000" not in masked


def test_friendly_date_formats() -> None:
    assert friendly_date("2024-03-12") == "12 Mar 2024"
    assert friendly_date("2024-03-12T12:00:00") == "12 Mar 2024, 12:00 pm"
    epoch = datetime(2024, 3, 12, 15, 45, tzinfo=timezone.utc).timestamp()
    assert friendly_date(int(epoch)) == "12 Mar 2024, 3:45 pm"
    assert friendly_date(str(int(epoch))) == "12 Mar 2024, 3:45 pm"
    assert friendly_date("Mar 12, 2024 3:45 pm") == "12 Mar 2024, 3:45 pm"
    assert friendly_date("not a date at all") is None
    assert friendly_date(None) is None


def test_post_title_with_and_without_date() -> None:
    assert post_title("posts", "12 Mar 2024", 1, 10) == "Post, 12 Mar 2024"
    assert post_title("stories", "3 May 2024", 2, 8) == "Story, 3 May 2024"
    assert post_title("posts", None, 4, 12) == "Post 4 of 12 in this export"


def test_highlight_preview_escapes_html_and_wraps_matches() -> None:
    html_out = highlight_preview("<script>alert(1)</script> Lisbon", ["Lisbon"])
    assert "<script>" not in html_out
    assert html.escape("<script>alert(1)</script>") in html_out or "&lt;script&gt;" in html_out
    assert "<mark>Lisbon</mark>" in html_out


def test_headline_fix_now_phone_and_email() -> None:
    assert (
        post_headline(["phone", "email"])
        == "Remove your phone number and your email address"
    )
    assert post_urgency(["phone", "email"]) == "fix_now"


def test_headline_review_political_and_religious() -> None:
    headline = post_headline(["political", "religious"])
    assert headline.startswith("Remove ")
    assert "your political views" in headline
    assert "your religious details" in headline
    assert post_urgency(["political", "religious"]) == "review"


def test_headline_optional_person() -> None:
    assert post_headline(["person"]) == "Consider removing names of people"
    assert post_urgency(["person"]) == "optional"


def test_headline_four_attributes_uses_also_found() -> None:
    attributes = ["phone", "email", "person", "gpe_loc"]
    headline = post_headline(attributes)
    assert headline.startswith("Remove ")
    assert " and " in headline
    also = also_found_line(attributes)
    assert also is not None
    assert also.startswith("Also found:")
    assert len(headline_attributes(attributes)[0]) == 2
    assert len(headline_attributes(attributes)[1]) == 2


def test_post_urgency_is_highest_of_attributes() -> None:
    assert post_urgency(["person", "phone"]) == "fix_now"
    assert post_urgency(["gpe_loc", "workplace"]) == "review"
    assert post_urgency(["person", "gpe_loc"]) == "optional"


def test_urgency_sort_order_fix_now_review_optional() -> None:
    from digital_footprint.display import URGENCY_RANK, build_post_cards

    rows = [
        {
            "post_id": "opt",
            "source": "posts",
            "attributes": ["person"],
            "evidence": [],
            "attributed_contribution": 9.0,
            "display_date": "1 Jan 2024",
            "source_index": 1,
            "source_total": 3,
        },
        {
            "post_id": "rev-low",
            "source": "posts",
            "attributes": ["workplace"],
            "evidence": [],
            "attributed_contribution": 1.0,
            "display_date": "1 Jan 2024",
            "source_index": 2,
            "source_total": 3,
        },
        {
            "post_id": "rev-high",
            "source": "posts",
            "attributes": ["political"],
            "evidence": [],
            "attributed_contribution": 5.0,
            "display_date": "1 Jan 2024",
            "source_index": 3,
            "source_total": 3,
        },
        {
            "post_id": "fix",
            "source": "posts",
            "attributes": ["email"],
            "evidence": [],
            "attributed_contribution": 0.1,
            "display_date": "1 Jan 2024",
            "source_index": 4,
            "source_total": 4,
        },
    ]
    cards = build_post_cards(rows)
    assert [card["urgency"] for card in cards] == [
        "fix_now",
        "review",
        "review",
        "optional",
    ]
    assert cards[1]["post_id"] == "rev-high"
    assert cards[2]["post_id"] == "rev-low"
    assert URGENCY_RANK["fix_now"] < URGENCY_RANK["review"] < URGENCY_RANK["optional"]


def test_snippet_window_highlights_match_beyond_200_characters() -> None:
    caption = ("x" * 250) + "Lisbon" + ("y" * 40)
    html_out = caption_snippet_html(caption, ["Lisbon"])
    assert html_out.startswith("...")
    assert "<mark>Lisbon</mark>" in html_out


def test_snippet_escapes_html_in_caption() -> None:
    html_out = caption_snippet_html("<script>alert(1)</script> Lisbon", ["Lisbon"])
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<mark>Lisbon</mark>" in html_out


def test_where_to_find_with_and_without_date() -> None:
    assert where_to_find("posts", "12 Mar 2024, 3:45 pm", 4, 12) == (
        "Post · 12 Mar 2024, 3:45 pm"
    )
    assert where_to_find("posts", None, 4, 12) == (
        "Post · no date in your export · #4 of 12 posts in your export"
    )
