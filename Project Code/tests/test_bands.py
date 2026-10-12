"""Risk-band cutoffs at numeric boundaries and reference fixture profiles."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

from digital_footprint.extraction import extract_attributes
from digital_footprint.ingestion import parse_export
from digital_footprint.scoring import compute_pds, normalise_pds, risk_band

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "make_fake_export.py"

_SPEC = importlib.util.spec_from_file_location("make_fake_export", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
make_fake_export = importlib.util.module_from_spec(_SPEC)
sys.modules["make_fake_export"] = make_fake_export
_SPEC.loader.exec_module(make_fake_export)

PROFILE_BANDS = {
    "quiet": "low",
    "mixed": "moderate",
    "heavy": "high",
}


def _require_spacy_model() -> None:
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy model en_core_web_sm is not installed")


def _unzip_profile(profile: str, tmp_path: Path) -> Path:
    zip_path = tmp_path / f"{profile}.zip"
    make_fake_export.write_fake_export(profile, zip_path)
    export_dir = tmp_path / profile
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(export_dir)
    return export_dir


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0999, "low"),
        (0.10, "moderate"),
        (0.2999, "moderate"),
        (0.30, "high"),
    ],
)
def test_risk_band_boundaries(score: float, expected: str) -> None:
    assert risk_band(score) == expected


@pytest.mark.parametrize("profile,expected_band", list(PROFILE_BANDS.items()))
def test_fixture_profiles_map_to_risk_bands(
    profile: str, expected_band: str, tmp_path: Path
) -> None:
    _require_spacy_model()
    export_dir = _unzip_profile(profile, tmp_path)
    records = parse_export(export_dir)
    instances = extract_attributes(records)
    _, breakdown = compute_pds(instances, is_public=True)
    normalised = normalise_pds(breakdown)
    assert risk_band(normalised) == expected_band
