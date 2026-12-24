"""Full caption shown in result cards: multi-line, masked, escaped, or missing."""

from __future__ import annotations


def _row(caption):
    return [
        {
            "post_id": "p1",
            "source": "posts",
            "attributes": ["email"],
            "evidence": [],
            "attributed_contribution": 1.0,
            "display_date": "12 Mar 2024",
            "source_index": 1,
            "source_total": 1,
            "caption_text": caption,
            "location_tag": None,
        }
    ]


def _render(caption):
    from app import templates
    from digital_footprint.display import build_post_cards

    cards = build_post_cards(_row(caption))
    return templates.env.get_template("results.html").render(
        css_version="1",
        normalised=0.1,
        band="low",
        band_word="Low",
        cards=cards,
        item_count=len(cards),
        n_fix=1,
        n_review=0,
        n_optional=0,
        low_cut=0.33,
        moderate_cut=0.66,
        low_width=33,
        moderate_width=33,
        high_width=34,
        marker_pct=10,
        method_used="rules",
    )


def test_long_multiline_caption_shown_in_full() -> None:
    caption = "First line\nSecond line\n" + ("a" * 500) + "\nLast line"
    html = _render(caption)
    assert "First line" in html
    assert "Second line" in html
    assert "Last line" in html
    assert "a" * 500 in html
    assert "..." not in html


def test_caption_phone_and_email_are_masked() -> None:
    html = _render("Call +91 90000 00000 or write alex.doe@example.com")
    assert "alex.doe@example.com" not in html
    assert "+91 90000 00000" not in html
    assert "al***@example.com" in html
    assert "*" in html


def test_caption_html_is_escaped() -> None:
    html = _render("<img src=x onerror=alert(1)> hello")
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_post_with_no_caption_shows_placeholder() -> None:
    for caption in (None, "", "   \n  "):
        assert "No caption" in _render(caption)
