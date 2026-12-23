"""Results page copy for a general audience on the heavy fixture."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
HEAVY_ZIP = ROOT / "fixtures" / "heavy.zip"
RAW_EMAIL = "alex.doe@example.com"
RAW_PHONE = "+91 90000 00000"


def _require_spacy_model() -> None:
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy model en_core_web_sm is not installed")


def test_results_page_plain_cards_for_flagged_posts() -> None:
    _require_spacy_model()
    if not HEAVY_ZIP.is_file():
        pytest.skip("fixtures/heavy.zip is not present")

    from app import app

    client = TestClient(app)
    with HEAVY_ZIP.open("rb") as handle:
        response = client.post(
            "/score",
            data={"visibility": "public"},
            files={"export_zip": ("heavy.zip", handle, "application/zip")},
        )
    assert response.status_code == 200
    html = response.text
    assert "posts contain potentially sensitive information" in html
    assert "Technical view" not in html
    assert "Sensitivity" not in html
    assert RAW_EMAIL not in html
    assert RAW_PHONE not in html
    assert "90000 00000" not in html

    count_match = re.search(
        r"(\d+) posts contain potentially sensitive information", html
    )
    assert count_match
    expected = int(count_match.group(1))
    assert html.count('class="post-card"') == expected
    assert expected > 0


def test_results_page_finding_chips_and_styled_stylesheet() -> None:
    _require_spacy_model()
    if not HEAVY_ZIP.is_file():
        pytest.skip("fixtures/heavy.zip is not present")

    from app import app

    client = TestClient(app)
    css = client.get("/static/style.css")
    assert css.status_code == 200
    assert b".post-card" in css.content

    with HEAVY_ZIP.open("rb") as handle:
        response = client.post(
            "/score",
            data={"visibility": "public"},
            files={"export_zip": ("heavy.zip", handle, "application/zip")},
        )
    assert response.status_code == 200
    html = response.text
    assert re.search(r"/static/style\.css\?v=\d+", html)
    assert html.count("Found in this post") == html.count('class="post-card"')
    assert html.count("Found in this post") > 0
    assert RAW_EMAIL not in html
    assert RAW_PHONE not in html
    assert "90000 00000" not in html
