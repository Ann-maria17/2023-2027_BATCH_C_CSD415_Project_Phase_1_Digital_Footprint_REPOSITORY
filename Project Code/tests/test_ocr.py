"""OCR integration tests with a fake OCR function (no model downloads)."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

from digital_footprint import hybrid, model_classifier, ocr, safe_zip
from digital_footprint.extraction import extract_attributes
from digital_footprint.scoring import compute_pds

POSTS = "your_instagram_activity/media/other_content.html"


def _html_block(caption: str, refs: list[str], ts: str = "2024-03-12T12:00:00") -> str:
    links = "".join(f'<a href="{ref}">media</a>' for ref in refs)
    return (
        '<main><div class="pam _a6-g uiBoxWhite">'
        f'<h2 class="_a6-h">{caption}</h2>{links}'
        f'<div class="_a6-o"><time datetime="{ts}">{ts}</time></div>'
        "</div></main>"
    )


def _make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _post(caption: str, ocr_text: str | None = None) -> dict:
    post = {
        "post_id": "p1",
        "caption_text": caption,
        "timestamp": "2024-03-12T12:00:00",
        "source": "posts",
        "audience": "public",
        "location_tag": None,
    }
    if ocr_text is not None:
        post["ocr_text"] = ocr_text
    return post


def test_read_text_loads_reader_once_and_never_logs(monkeypatch, caplog) -> None:
    created = []

    class FakeReader:
        def __init__(self, langs, gpu):
            created.append((langs, gpu))

        def readtext(self, path):
            if "bad" in path:
                raise RuntimeError("read failed")
            return [([], "hello", 0.99)]

    fake_module = type(sys)("easyocr")
    fake_module.Reader = FakeReader
    monkeypatch.setitem(sys.modules, "easyocr", fake_module)
    monkeypatch.setattr(ocr, "_READER", None)

    assert ocr.read_text("good.jpg") == "hello"
    assert ocr.read_text("good2.jpg") == "hello"
    assert created == [(["en"], False)]
    assert ocr.read_text("bad.jpg") is None
    assert caplog.text == ""


def test_safe_zip_extracts_only_referenced_images_and_skips_bad_ones(tmp_path, monkeypatch) -> None:
    html = _html_block("caption", ["media/a.jpg", "media/b.png"])
    z = _make_zip(
        tmp_path / "a.zip",
        {
            POSTS: html.encode(),
            "media/a.jpg": b"a" * 1000,
            "media/b.png": b"b" * 100,
            "media/unused.jpg": b"u" * 1000,
            "messages/inbox/secret.jpg": b"secret",
        },
    )
    dest = tmp_path / "out"
    written = safe_zip.extract_whitelisted(
        z, dest, extra_files=["media/a.jpg", "media/b.png", "media/missing.jpg",
                              "media/unused.jpg", "../evil.jpg", "messages/inbox/secret.jpg"]
    )
    assert POSTS in written
    assert "media/a.jpg" in written
    assert "media/b.png" in written
    files = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    assert "media/a.jpg" in files
    assert "media/b.png" in files
    assert "media/unused.jpg" in files
    assert "media/missing.jpg" not in files
    assert not any("secret" in name for name in files)
    assert not (tmp_path / "evil.jpg").exists()

    # Unreferenced images are not extracted when not in extra_files.
    dest2 = tmp_path / "out2"
    written2 = safe_zip.extract_whitelisted(z, dest2, extra_files=["media/a.jpg"])
    assert written2 == [POSTS, "media/a.jpg"]

    # Oversized image is skipped, not a failure.
    monkeypatch.setattr(safe_zip, "MAX_MEMBER_BYTES", 500)
    dest3 = tmp_path / "out3"
    written3 = safe_zip.extract_whitelisted(z, dest3, extra_files=["media/a.jpg", "media/b.png"])
    assert POSTS in written3
    assert "media/b.png" in written3
    assert "media/a.jpg" not in written3


def test_ocr_all_images_for_one_post_skips_failures_and_keeps_post_id(
    tmp_path, monkeypatch
) -> None:
    import tempfile

    from fastapi import UploadFile

    from app import _read_posts

    html = _html_block("Sunset", ["media/a.jpg", "media/b.png", "media/c.jpg"])
    z = _make_zip(
        tmp_path / "a.zip",
        {POSTS: html.encode(), "media/a.jpg": b"a", "media/b.png": b"b"},
    )

    # a.jpg fails, b.png works, c.jpg is missing from the zip.
    def fake_read_text(path):
        if str(path).endswith("a.jpg"):
            raise RuntimeError("OCR failed")
        return "Contact alex@example.com"

    monkeypatch.setattr(ocr, "read_text", fake_read_text)
    with tempfile.TemporaryDirectory(dir=tmp_path) as tmp:
        with open(z, "rb") as handle:
            upload = UploadFile(filename="a.zip", file=handle)
            posts = _read_posts(upload, Path(tmp))
        assert len(posts) == 1
        assert posts[0]["post_id"] == "media/a.jpg"
        assert posts[0]["source"] == "posts"
        assert posts[0]["ocr_text"] == "Contact alex@example.com"
        assert Path(tmp).is_dir()
    assert not Path(tmp).exists()


def test_ocr_text_uses_ocr_modality_and_duplicate_is_not_counted_twice() -> None:
    caption = "Email me at a@b.com and I am married"
    caption_only = extract_attributes([_post(caption)])
    with_ocr = extract_attributes([_post(caption, ocr_text=caption)])

    keys = [
        (r["attribute_type"], r["evidence_text"].strip().casefold())
        for r in with_ocr
    ]
    assert len(keys) == len(set(keys))
    assert all(r["modality"] == "caption" for r in with_ocr)

    pds_caption, breakdown_caption = compute_pds(caption_only, is_public=True)
    pds_ocr, breakdown_ocr = compute_pds(with_ocr, is_public=True)
    assert pds_ocr == pytest.approx(pds_caption)
    assert [b["contribution"] for b in breakdown_ocr] == pytest.approx(
        [b["contribution"] for b in breakdown_caption]
    )

    # New OCR-only findings use modality="ocr" and the same post_id.
    fresh = extract_attributes([_post("Nice day", ocr_text="Call +91 90000 00000")])
    ocr_records = [r for r in fresh if r["modality"] == "ocr"]
    assert ocr_records
    assert all(r["source_post_id"] == "p1" for r in ocr_records)
    assert any(r["attribute_type"] == "phone" for r in ocr_records)


def test_hybrid_sends_only_caption_to_zero_shot_and_uses_ner_for_ocr(
    monkeypatch,
) -> None:
    calls = []
    ner_calls = []

    def fake_extract(posts):
        return []

    def fake_classify(text, **kwargs):
        calls.append(text)
        if text == "OCR text":
            raise AssertionError("OCR text must not go to the zero-shot model")
        return [{"type": "person", "text": "Alice", "confidence": 0.99}]

    def fake_classify_ner(text):
        ner_calls.append(text)
        return [{"type": "person", "text": "Alice", "confidence": 0.99}]

    monkeypatch.setattr(hybrid.extraction, "extract_attributes", fake_extract)
    monkeypatch.setattr(model_classifier, "classify", fake_classify)
    monkeypatch.setattr(model_classifier, "classify_ner", fake_classify_ner)

    post = _post("Caption text", ocr_text="OCR text")
    records, method_used = hybrid.run_hybrid([post])
    assert method_used == "hybrid"
    assert calls == ["Caption text"]
    assert ner_calls == ["OCR text"]
    person = [r for r in records if r["attribute_type"] == "person"]
    assert len(person) == 1
    assert person[0]["modality"] == "caption"
    assert person[0]["source_post_id"] == "p1"

    # A new name from OCR NER is kept with modality="ocr".
    monkeypatch.setattr(
        model_classifier,
        "classify_ner",
        lambda text: [{"type": "person", "text": "Ravi", "confidence": 0.97}],
    )
    records, _ = hybrid.run_hybrid([_post("Nice day", ocr_text="OCR text")])
    ocr_people = [
        r for r in records if r["attribute_type"] == "person" and r["modality"] == "ocr"
    ]
    assert [r["evidence_text"] for r in ocr_people] == ["Ravi"]


def test_garbled_ocr_does_not_get_zero_shot_or_religious_finding(monkeypatch) -> None:
    garbled = "hcurhc b1b1e x9z"

    def fake_classify(text, **kwargs):
        if text == garbled:
            raise AssertionError("OCR text must not go to the zero-shot model")
        return []

    monkeypatch.setattr(model_classifier, "classify", fake_classify)
    monkeypatch.setattr(model_classifier, "classify_ner", lambda text: [])

    records, method_used = hybrid.run_hybrid(
        [_post("Nice day", ocr_text=garbled)]
    )
    assert method_used == "hybrid"
    assert all(r["attribute_type"] != "religious" for r in records)


def test_ocr_keyword_rules_still_find_zero_shot_types(monkeypatch) -> None:
    def fake_classify(text, **kwargs):
        if "church" in text:
            raise AssertionError("OCR text must not go to the zero-shot model")
        return []

    monkeypatch.setattr(model_classifier, "classify", fake_classify)
    monkeypatch.setattr(model_classifier, "classify_ner", lambda text: [])

    post = _post("Nice day", ocr_text="we went to church")
    records, method_used = hybrid.run_hybrid([post])
    assert method_used == "hybrid"
    religious = [r for r in records if r["attribute_type"] == "religious"]
    assert len(religious) == 1
    assert religious[0]["evidence_text"].lower() == "church"
    assert religious[0]["modality"] == "ocr"
