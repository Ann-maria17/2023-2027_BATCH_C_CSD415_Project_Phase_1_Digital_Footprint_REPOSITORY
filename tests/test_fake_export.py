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
