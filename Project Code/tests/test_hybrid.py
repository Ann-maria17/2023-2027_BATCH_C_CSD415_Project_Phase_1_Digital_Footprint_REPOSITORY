"""Tests for the web-app hybrid classifier and the /scan job flow (no model downloads)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from digital_footprint import hybrid, model_classifier

ROOT = Path(__file__).resolve().parents[1]
HEAVY_ZIP = ROOT / "fixtures" / "heavy.zip"


def _post(post_id="p1", caption="I am married", **extra):
    post = {
        "post_id": post_id,
        "caption_text": caption,
        "timestamp": "2024-03-12T12:00:00",
        "source": "posts",
        "audience": "public",
        "location_tag": None,
    }
    post.update(extra)
    return post


def test_hybrid_type_selection_and_use_cache_false(monkeypatch) -> None:
    def fake_extract(posts):
        return [
            {
                "attribute_type": "relationship",
                "evidence_text": "married",
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "caption",
                "confidence": 1.0,
                "audience": "public",
            },
            {
                "attribute_type": "person",
                "evidence_text": "rules-person",
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "caption",
                "confidence": 1.0,
                "audience": "public",
            },
            {
                "attribute_type": "address",
                "evidence_text": "Paris",
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "caption",
                "confidence": 1.0,
                "audience": "public",
            },
        ]

    calls = []

    def fake_classify(caption, **kwargs):
        calls.append({"caption": caption, **kwargs})
        return [
            {"type": "relationship", "text": "models-rel", "confidence": 0.95},
            {"type": "person", "text": "Alice", "confidence": 0.97},
            {"type": "gpe_loc", "text": "Berlin", "confidence": 0.96},
            {"type": "political", "text": "caption", "confidence": 0.91},
            {"type": "email", "text": "a@b.com", "confidence": 1.0},
            {"type": "address", "text": "Paris", "confidence": 1.0},
        ]

    monkeypatch.setattr(hybrid.extraction, "extract_attributes", fake_extract)
    monkeypatch.setattr(model_classifier, "classify", fake_classify)

    seen_progress = []
    posts = [_post(location_tag="Paris")]
    records, method_used = hybrid.run_hybrid(
        posts, lambda done, total: seen_progress.append((done, total))
    )

    assert method_used == "hybrid"
    assert len(calls) == 1
    assert calls[0]["use_cache"] is False
    assert calls[0]["location_tag"] == "Paris"
    assert calls[0]["thresholds"]["relationship"] == 0.5
    assert calls[0]["thresholds"]["religious"] == 0.95
    assert calls[0]["thresholds"]["political"] == 0.9

    found = [(r["attribute_type"], r["evidence_text"]) for r in records]
    assert ("relationship", "married") not in found
    assert ("relationship", "models-rel") in found
    assert ("person", "Alice") in found
    assert ("person", "rules-person") not in found
    assert ("gpe_loc", "Berlin") in found
    assert ("political", "caption") in found
    assert ("email", "a@b.com") not in found
    # Address comes from the rules only, so the tag is counted once.
    assert [t for t, _ in found].count("address") == 1
    assert ("address", "Paris") in found

    for record in records:
        if record["evidence_text"] in ("Alice", "Berlin", "caption"):
            assert record["source"] == "posts"
            assert record["timestamp"] == "2024-03-12T12:00:00"
            assert record["audience"] == "public"
            assert set(record) == {
                "attribute_type",
                "evidence_text",
                "source_post_id",
                "timestamp",
                "source",
                "modality",
                "confidence",
                "audience",
            }
    assert seen_progress[0] == (0, 1)
    assert seen_progress[-1] == (1, 1)


def test_hybrid_uses_rules_for_all_types_on_model_failure(monkeypatch) -> None:
    def fake_extract(posts):
        return [
            {
                "attribute_type": kind,
                "evidence_text": f"rules-{kind}",
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "caption",
                "confidence": 1.0,
                "audience": "public",
            }
            for kind in ("relationship", "person", "political", "address")
        ]

    def failing_classify(caption, **kwargs):
        raise RuntimeError("The model classifier needs transformers and torch.")

    monkeypatch.setattr(hybrid.extraction, "extract_attributes", fake_extract)
    monkeypatch.setattr(model_classifier, "classify", failing_classify)

    records, method_used = hybrid.run_hybrid([_post()])
    assert method_used == "rules"
    assert {r["attribute_type"] for r in records} == {
        "relationship",
        "person",
        "political",
        "address",
    }
    assert all(r["evidence_text"].startswith("rules-") for r in records)


def test_scan_progress_results_flow(monkeypatch) -> None:
    if not HEAVY_ZIP.is_file():
        pytest.skip("fixtures/heavy.zip is not present")

    from fastapi.testclient import TestClient

    from app import app

    def fake_run(posts, progress=None):
        assert len(posts) > 0
        if progress is not None:
            progress(len(posts), len(posts))
        return [], "hybrid"

    monkeypatch.setattr(hybrid, "run_hybrid", fake_run)

    client = TestClient(app)
    with HEAVY_ZIP.open("rb") as handle:
        response = client.post(
            "/scan",
            data={"visibility": "public"},
            files={"export_zip": ("heavy.zip", handle, "application/zip")},
        )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    info = None
    for _ in range(100):
        info = client.get(f"/progress/{job_id}").json()
        if info["finished"]:
            break
        time.sleep(0.05)
    assert info is not None
    assert info["finished"] is True
    assert info["error"] is None
    assert info["done"] == info["total"]
    assert info["total"] > 0

    page = client.get(f"/results/{job_id}", follow_redirects=False)
    assert page.status_code == 200
    assert "models and the rules" in page.text

    # The job is deleted after it is shown.
    again = client.get(f"/results/{job_id}", follow_redirects=False)
    assert again.status_code == 303
    assert again.headers["location"] == "/"

    missing = client.get("/results/does-not-exist", follow_redirects=False)
    assert missing.status_code == 303
    assert missing.headers["location"] == "/"


def test_scan_returns_json_errors() -> None:
    from fastapi.testclient import TestClient

    from app import app

    client = TestClient(app)
    response = client.post(
        "/scan",
        files={"export_zip": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json() == {
        "error": "Upload a .zip of your Instagram data export."
    }


def test_hybrid_keeps_two_different_names_and_places_and_counts_type_once(
    monkeypatch,
) -> None:
    from digital_footprint.scoring import compute_pds

    def fake_extract(posts):
        return []

    findings = [
        {"type": "person", "text": "Alice", "confidence": 0.97},
        {"type": "person", "text": "Bob", "confidence": 0.96},
        {"type": "person", "text": "alice", "confidence": 0.95},
        {"type": "gpe_loc", "text": "Paris", "confidence": 0.95},
        {"type": "gpe_loc", "text": "Berlin", "confidence": 0.94},
        {"type": "gpe_loc", "text": "PARIS", "confidence": 0.93},
    ]

    monkeypatch.setattr(hybrid.extraction, "extract_attributes", fake_extract)
    monkeypatch.setattr(model_classifier, "classify", lambda *a, **k: findings)

    records, method_used = hybrid.run_hybrid([_post()])
    assert method_used == "hybrid"
    people = [
        r["evidence_text"] for r in records if r["attribute_type"] == "person"
    ]
    places = [
        r["evidence_text"] for r in records if r["attribute_type"] == "gpe_loc"
    ]
    assert people == ["Alice", "Bob"]
    assert places == ["Paris", "Berlin"]

    _, breakdown = compute_pds(records, is_public=True)
    assert [row["attribute"] for row in breakdown] == ["gpe_loc", "person"]
    assert all(row["post_count"] == 1 for row in breakdown)

    single_post = {"post_id": "p1", "caption_text": "", "timestamp": "2024-03-12T12:00:00",
                   "source": "posts", "audience": "public", "location_tag": None}
    one_each = [
        {"type": "person", "text": "Alice", "confidence": 0.97},
        {"type": "gpe_loc", "text": "Paris", "confidence": 0.95},
    ]
    monkeypatch.setattr(model_classifier, "classify", lambda *a, **k: one_each)
    single_records, _ = hybrid.run_hybrid([single_post])
    pds_many, _ = compute_pds(records, is_public=True)
    pds_one, _ = compute_pds(single_records, is_public=True)
    assert pds_many == pytest.approx(pds_one)


@pytest.mark.parametrize(
    ("caption", "score", "kept"),
    [
        ("blue mug", 0.65, True),
        ("blue mug", 0.6499, False),
        ("blue mug", 0.6315, False),
        ("I am married", 0.5, True),
        ("We got engaged last week", 0.55, True),
        ("my boyfriend and I", 0.649, True),
        ("I am married", 0.4999, False),
        ("updating my feed", 0.55, False),
        ("I am married", 0.2, False),
    ],
)
def test_relationship_flag_needs_high_score_or_keyword(
    monkeypatch, caption, score, kept
) -> None:
    monkeypatch.setattr(hybrid.extraction, "extract_attributes", lambda posts: [])
    monkeypatch.setattr(
        model_classifier,
        "classify",
        lambda *a, **k: [
            {"type": "relationship", "text": caption, "confidence": score}
        ],
    )
    records, method_used = hybrid.run_hybrid([_post(caption=caption)])
    assert method_used == "hybrid"
    found = [r for r in records if r["attribute_type"] == "relationship"]
    assert bool(found) is kept
    if kept:
        assert found[0]["modality"] == "caption"
        assert found[0]["confidence"] == pytest.approx(score)
