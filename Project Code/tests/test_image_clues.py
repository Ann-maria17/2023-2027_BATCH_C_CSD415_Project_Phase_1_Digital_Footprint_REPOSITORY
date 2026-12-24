"""CLIP image clue tests with a fake classifier (no model downloads)."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import pytest

from digital_footprint import config, display, image_clues, hybrid, model_classifier
from digital_footprint.extraction import extract_attributes
from digital_footprint.scoring import (
    compute_pds,
    compute_post_breakdown,
    instance_difficulty,
)

POSTS = "your_instagram_activity/media/other_content.html"

LABEL_ID = "a photo of an ID card"
LABEL_UNIFORM = "a photo of a person in a school or work uniform"
LABEL_HOUSE = "a photo of a house name board or house number"
LABEL_PLATE = "a photo of a vehicle number plate"
LABEL_LANDMARK = "a photo of a recognisable landmark"
LABEL_ORDINARY = "an ordinary everyday photo"


def _html_block(caption: str, refs: list[str], ts: str = "2024-03-12T12:00:00") -> str:
    links = "".join(f'<a href="{ref}">media</a>' for ref in refs)
    return (
        '<main><div class="pam _a6-g uiBoxWhite">'
        f'<h2 class="_a6-h">{caption}</h2>{links}'
        f'<div class="_a6-o"><time datetime="{ts}">{ts}</time></div>'
        "</div></main>"
    )


def _post(caption: str = "Nice day", **extra) -> dict:
    post = {
        "post_id": "p1",
        "caption_text": caption,
        "timestamp": "2024-03-12T12:00:00",
        "source": "posts",
        "audience": "public",
        "location_tag": None,
    }
    post.update(extra)
    return post


def _fake_classifier(results_by_name: dict[str, list[dict]]):
    def classify(path, candidate_labels=None):
        name = Path(path).name
        if name not in results_by_name:
            raise RuntimeError("bad image")
        return results_by_name[name]

    return classify


def test_threshold_accepts_080_and_rejects_079() -> None:
    accepted = image_clues.clue_for(LABEL_UNIFORM, 0.8)
    rejected = image_clues.clue_for(LABEL_UNIFORM, 0.79)
    assert accepted is not None
    assert accepted["attribute_type"] == "workplace"
    assert rejected is None


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        (LABEL_UNIFORM, "workplace"),
        (LABEL_HOUSE, "address"),
        (LABEL_LANDMARK, "gpe_loc"),
    ],
)
def test_scored_labels_map_to_types(label: str, expected: str) -> None:
    clue = image_clues.clue_for(label, 0.9)
    assert clue is not None
    assert clue["attribute_type"] == expected
    assert clue["label"] == label
    assert clue["score"] == pytest.approx(0.9)


def test_id_card_and_number_plate_are_warnings_only() -> None:
    id_clue = image_clues.clue_for(LABEL_ID, 0.9)
    plate_clue = image_clues.clue_for(LABEL_PLATE, 0.9)
    assert id_clue == {"warning": "ID card", "label": LABEL_ID, "score": 0.9}
    assert plate_clue == {"warning": "Number plate", "label": LABEL_PLATE, "score": 0.9}
    assert image_clues.clue_for(LABEL_ORDINARY, 0.99) is None


def test_labels_match_try_image_clues_script() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "try_image_clues.py"
    text = script.read_text(encoding="utf-8")
    for label in config.IMAGE_CLUE_LABELS:
        assert f'"{label}"' in text


def test_object_clues_use_object_modality_and_difficulty_2() -> None:
    post = _post(
        object_clues=[
            {"attribute_type": "gpe_loc", "label": LABEL_LANDMARK, "score": 0.95}
        ],
        image_warnings=["ID card"],
    )
    records = extract_attributes([post])
    assert len(records) == 1
    record = records[0]
    assert record["attribute_type"] == "gpe_loc"
    assert record["modality"] == "object"
    assert record["confidence"] == pytest.approx(0.95)
    assert record["source_post_id"] == "p1"
    assert instance_difficulty(record) == 2.0


def test_object_clue_type_counted_once_per_post() -> None:
    post = _post(
        object_clues=[
            {"attribute_type": "workplace", "label": LABEL_UNIFORM, "score": 0.9},
            {"attribute_type": "workplace", "label": LABEL_UNIFORM, "score": 0.95},
        ]
    )
    records = extract_attributes([post])
    object_records = [r for r in records if r["modality"] == "object"]
    assert len(object_records) == 1
    assert object_records[0]["confidence"] == pytest.approx(0.9)


def test_attach_image_clues_runs_on_zip_images_then_deletes_temp(
    tmp_path, monkeypatch, caplog
) -> None:
    from fastapi import UploadFile

    from app import _read_posts

    html = _html_block("Sunset", ["media/a.jpg", "media/b.jpg"])
    zip_path = tmp_path / "a.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(POSTS, html.encode())
        zf.writestr("media/a.jpg", b"a")
        zf.writestr("media/b.jpg", b"b")

    fake = _fake_classifier(
        {
            "a.jpg": [{"label": LABEL_LANDMARK, "score": 0.91}],
            "b.jpg": [{"label": LABEL_ID, "score": 0.88}],
        }
    )
    monkeypatch.setattr(image_clues, "_CLASSIFIER", fake)
    monkeypatch.setattr(image_clues, "_LOAD_FAILED", False)

    with tempfile.TemporaryDirectory(dir=tmp_path) as tmp:
        with zip_path.open("rb") as handle:
            upload = UploadFile(filename="a.zip", file=handle)
            posts = _read_posts(upload, Path(tmp))
        assert posts[0]["object_clues"] == [
            {"attribute_type": "gpe_loc", "label": LABEL_LANDMARK, "score": 0.91}
        ]
        assert posts[0]["image_warnings"] == ["ID card"]
        assert Path(tmp).is_dir()
    assert not Path(tmp).exists()
    assert caplog.text == ""


def test_classifier_failure_and_bad_image_do_not_stop_scan(monkeypatch, caplog) -> None:
    fake = _fake_classifier({"good.jpg": [{"label": LABEL_HOUSE, "score": 0.85}]})
    monkeypatch.setattr(image_clues, "_CLASSIFIER", fake)
    monkeypatch.setattr(image_clues, "_LOAD_FAILED", False)

    posts = [
        _post(post_id="p1", image_refs=["media/bad.jpg", "media/good.jpg"]),
        _post(post_id="p2", image_refs=["media/bad.jpg"]),
    ]

    def path_for_ref(ref):
        return Path("Project Code") / ref

    # Use real temp files so the path checks pass.
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("bad.jpg", "good.jpg"):
            (Path(tmp) / "media").mkdir(exist_ok=True)
            (Path(tmp) / "media" / name).write_bytes(b"x")

        def temp_path_for_ref(ref):
            return Path(tmp) / ref

        image_clues.attach_image_clues(posts, temp_path_for_ref)
        for post in posts:
            for ref in post.get("image_refs") or []:
                pass
    assert posts[0]["object_clues"] == [
        {"attribute_type": "address", "label": LABEL_HOUSE, "score": 0.85}
    ]
    assert "image_warnings" not in posts[0]
    assert "object_clues" not in posts[1]
    assert caplog.text == ""


def test_model_load_failure_finishes_without_clues(monkeypatch) -> None:
    monkeypatch.setattr(image_clues, "_CLASSIFIER", None)
    monkeypatch.setattr(image_clues, "_LOAD_FAILED", True)
    post = _post(image_refs=["media/a.jpg"])
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "media").mkdir()
        (Path(tmp) / "media" / "a.jpg").write_bytes(b"x")
        image_clues.attach_image_clues([post], lambda ref: Path(tmp) / ref)
    assert "object_clues" not in post
    assert "image_warnings" not in post


def test_landmark_survives_run_hybrid_even_when_rules_place_is_discarded(
    monkeypatch,
) -> None:
    def fake_extract(posts):
        return [
            {
                "attribute_type": "gpe_loc",
                "evidence_text": "Paris",
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "caption",
                "confidence": 1.0,
                "audience": "public",
            },
            {
                "attribute_type": "gpe_loc",
                "evidence_text": LABEL_LANDMARK,
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "object",
                "confidence": 0.93,
                "audience": "public",
            },
        ]

    def fake_classify(text, **kwargs):
        return [{"type": "gpe_loc", "text": "Berlin", "confidence": 0.95}]

    monkeypatch.setattr(hybrid.extraction, "extract_attributes", fake_extract)
    monkeypatch.setattr(model_classifier, "classify", fake_classify)

    records, method_used = hybrid.run_hybrid([_post()])
    assert method_used == "hybrid"
    gpe = [r for r in records if r["attribute_type"] == "gpe_loc"]
    # Two different places in one post are both kept.
    assert [(r["modality"], r["evidence_text"]) for r in gpe] == [
        ("object", LABEL_LANDMARK),
        ("caption", "Berlin"),
    ]
    assert gpe[0]["confidence"] == pytest.approx(0.93)
    # The score still counts gpe_loc once for this post.
    _, breakdown = compute_pds(records, is_public=True)
    gpe_rows = [row for row in breakdown if row["attribute"] == "gpe_loc"]
    assert len(gpe_rows) == 1
    assert gpe_rows[0]["post_count"] == 1


def test_photo_clue_skipped_when_post_already_has_that_type(monkeypatch) -> None:
    def fake_extract(posts):
        return [
            {
                "attribute_type": "workplace",
                "evidence_text": "proud to work at",
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "caption",
                "confidence": 1.0,
                "audience": "public",
            },
            {
                "attribute_type": "workplace",
                "evidence_text": LABEL_UNIFORM,
                "source_post_id": "p1",
                "timestamp": "2024-03-12T12:00:00",
                "source": "posts",
                "modality": "object",
                "confidence": 0.95,
                "audience": "public",
            },
        ]

    monkeypatch.setattr(hybrid.extraction, "extract_attributes", fake_extract)
    monkeypatch.setattr(model_classifier, "classify", lambda *a, **k: [])

    records, method_used = hybrid.run_hybrid([_post()])
    assert method_used == "hybrid"
    workplace = [r for r in records if r["attribute_type"] == "workplace"]
    assert len(workplace) == 1
    assert workplace[0]["modality"] == "caption"


def test_warning_only_post_gets_review_card_with_score_0() -> None:
    post = _post(image_warnings=["ID card"], post_id="p1")
    pds, breakdown = compute_pds([], is_public=True)
    assert pds == 0.0
    assert breakdown == []
    rows = compute_post_breakdown([], breakdown, posts=[post])
    assert len(rows) == 1
    assert rows[0]["attributed_contribution"] == 0.0
    assert rows[0]["attributes"] == []
    assert rows[0]["image_warnings"] == ["ID card"]

    cards = display.build_post_cards(rows)
    assert len(cards) == 1
    card = cards[0]
    assert card["urgency"] == "review"
    assert card["attributed_contribution"] == 0.0
    assert card["warnings"] == ["ID card in photo"]
    assert "ID card in photo" in card["findings"]


def test_photo_clue_finding_says_it_came_from_photo() -> None:
    post = _post(
        caption="Nice day",
        object_clues=[
            {"attribute_type": "gpe_loc", "label": LABEL_LANDMARK, "score": 0.92}
        ],
    )
    instances = extract_attributes([post])
    _, breakdown = compute_pds(instances, is_public=True)
    rows = compute_post_breakdown(instances, breakdown, posts=[post])
    cards = display.build_post_cards(rows)
    assert any("Recognisable landmark in photo" in f for f in cards[0]["findings"])
    assert all("a photo of" not in f for f in cards[0]["findings"])
