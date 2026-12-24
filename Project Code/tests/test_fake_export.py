"""Build fake Instagram HTML exports and parse them."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "make_fake_export.py"

_SPEC = importlib.util.spec_from_file_location("make_fake_export", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
make_fake_export = importlib.util.module_from_spec(_SPEC)
sys.modules["make_fake_export"] = make_fake_export
_SPEC.loader.exec_module(make_fake_export)

from digital_footprint.ingestion import parse_export  # noqa: E402

PROFILE_SOURCES = {
    "quiet": {"posts"},
    "mixed": {"posts", "stories", "comments"},
    "heavy": {"posts", "profile_photos", "stories", "comments"},
}

SENSITIVE_TYPES = {
    "email",
    "phone",
    "relationship",
    "religious",
    "political",
    "workplace",
}


def _unzip_profile(profile: str, tmp_path: Path) -> Path:
    zip_path = tmp_path / f"{profile}.zip"
    make_fake_export.write_fake_export(profile, zip_path)
    export_dir = tmp_path / profile
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(export_dir)
    return export_dir


@pytest.mark.parametrize("profile", ["quiet", "mixed", "heavy"])
def test_fake_export_sources_and_no_messages(profile: str, tmp_path: Path) -> None:
    export_dir = _unzip_profile(profile, tmp_path)
    records = parse_export(export_dir)
    counts = Counter(record["source"] for record in records)

    for source in PROFILE_SOURCES[profile]:
        assert counts[source] > 0, f"{profile} expected records in {source}"

    blob = " ".join(
        f"{record.get('caption_text', '')} {record.get('post_id', '')}"
        for record in records
    ).lower()
    assert "secret_dm_token_do_not_parse" not in blob
    assert "messages/" not in blob
    assert "inbox/" not in blob


def test_quiet_has_no_sensitive_keyword_or_contact_attributes(tmp_path: Path) -> None:
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy model en_core_web_sm is not installed")

    from digital_footprint.extraction import extract_attributes

    export_dir = _unzip_profile("quiet", tmp_path)
    records = parse_export(export_dir)
    instances = extract_attributes(records)
    leaked = [
        instance
        for instance in instances
        if instance["attribute_type"] in SENSITIVE_TYPES
    ]
    assert leaked == []


def test_photo_export_makes_one_neutral_post_per_photo(tmp_path: Path) -> None:
    photos = tmp_path / "my photos"
    photos.mkdir()
    (photos / "a.jpg").write_bytes(b"jpeg-a")
    (photos / "b.PNG").write_bytes(b"png-b")
    (photos / "notes.txt").write_text("not a photo", encoding="utf-8")
    out = tmp_path / "photos.zip"

    make_fake_export.write_photo_export(photos, out)

    export_dir = tmp_path / "export"
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        archive.extractall(export_dir)
    assert "media/photo_001.jpg" in names
    assert "media/photo_002.png" in names
    records = parse_export(export_dir)
    assert len(records) == 2
    assert all(record["source"] == "posts" for record in records)
    assert all(record["caption_text"].startswith("Photo ") for record in records)
    assert [record["image_refs"] for record in records] == [
        ["media/photo_001.jpg"],
        ["media/photo_002.png"],
    ]
    assert not (photos / "media").exists()


def test_photo_profile_exports_keep_old_zips_and_attach_photos(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for name in (
        "normal1.jpg",
        "normal2.jpg",
        "id1.jpg",
        "uniform1.jpg",
        "house1.jpg",
        "plate1.jpg",
        "landmark1.jpg",
        "unrelated.txt",
    ):
        (photos / name).write_bytes(b"x")

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    old = out_dir / "heavy.zip"
    old.write_bytes(b"old zip")

    paths, rows = make_fake_export.write_photo_exports(photos, out_dir)
    assert [p.name for p in paths] == [
        "quiet_photos.zip",
        "mixed_photos.zip",
        "heavy_photos.zip",
    ]
    assert old.read_bytes() == b"old zip"
    assert len(list(out_dir.glob("*_photos.zip"))) == 3
    assert rows
    table = make_fake_export.format_post_table(rows)
    assert "Should detect" in table
    assert "Recognisable" not in table  # table uses plain expected labels

    for name in ("quiet_photos.zip", "mixed_photos.zip", "heavy_photos.zip"):
        export_dir = tmp_path / name.replace(".zip", "")
        with zipfile.ZipFile(out_dir / name) as archive:
            archive.extractall(export_dir)
        records = parse_export(export_dir)
        assert records, name
        assert all("image_refs" in record for record in records if record["source"] == "posts")
        # Only the zip is written; nothing lands in the photo folder.
        assert not (photos / "media").exists()

    quiet_dir = tmp_path / "quiet_photos"
    quiet_records = parse_export(quiet_dir)
    paths_in_zip = {
        record["image_refs"][0]
        for record in quiet_records
        if record.get("image_refs")
    }
    assert paths_in_zip
    assert all("normal" not in name for name in paths_in_zip)
