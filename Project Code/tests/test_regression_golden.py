"""Pipeline scores on the fake export must match the frozen golden snapshot."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

from digital_footprint.extraction import extract_attributes
from digital_footprint.ingestion import parse_export
from digital_footprint.scoring import compute_pds, normalise_pds, risk_band

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
SCRIPT_PATH = ROOT / "scripts" / "make_fake_export.py"
GOLDEN_PROFILE = "mixed"

_SPEC = importlib.util.spec_from_file_location("make_fake_export", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
make_fake_export = importlib.util.module_from_spec(_SPEC)
sys.modules["make_fake_export"] = make_fake_export
_SPEC.loader.exec_module(make_fake_export)


def _require_spacy_model() -> None:
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy model en_core_web_sm is not installed")


def _round_obj(obj: object) -> object:
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {key: _round_obj(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_round_obj(item) for item in obj]
    return obj


def _unzip_profile(profile: str, tmp_path: Path) -> Path:
    zip_path = tmp_path / f"{profile}.zip"
    make_fake_export.write_fake_export(profile, zip_path)
    export_dir = tmp_path / profile
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(export_dir)
    return export_dir


def _pipeline_snapshot(instances: list, is_public: bool) -> dict:
    pds, breakdown = compute_pds(instances, is_public=is_public)
    normalised = normalise_pds(breakdown)
    band = risk_band(normalised)
    return _round_obj(
        {
            "pds": pds,
            "normalised": normalised,
            "band": band,
            "breakdown": breakdown,
        }
    )


def _assert_matches_golden(actual: dict, expected: dict) -> None:
    assert actual["pds"] == expected["pds"]
    assert actual["normalised"] == expected["normalised"]
    assert actual["band"] == expected["band"]
    assert len(actual["breakdown"]) == len(expected["breakdown"])
    for actual_row, expected_row in zip(actual["breakdown"], expected["breakdown"]):
        for key, value in expected_row.items():
            assert actual_row[key] == value, key


@pytest.mark.parametrize("visibility", ["public", "private"])
def test_fake_export_matches_golden_baseline(
    visibility: str, tmp_path: Path
) -> None:
    _require_spacy_model()
    export_dir = _unzip_profile(GOLDEN_PROFILE, tmp_path)
    instances = extract_attributes(parse_export(export_dir))
    actual = _pipeline_snapshot(instances, is_public=(visibility == "public"))
    expected = json.loads(
        (GOLDEN_DIR / f"baseline_{visibility}.json").read_text(encoding="utf-8")
    )
    _assert_matches_golden(actual, expected)
