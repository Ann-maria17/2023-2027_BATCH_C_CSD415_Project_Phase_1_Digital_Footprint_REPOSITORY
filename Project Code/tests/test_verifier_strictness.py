"""Threshold override and sweep: lower bars keep at least as many candidates."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from digital_footprint import verifier
from digital_footprint.config import VERIFIER_MIN_CONFIDENCE
from digital_footprint.extraction import extract_attributes

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_classifier.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_classifier", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_spacy_model() -> None:
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy model en_core_web_sm is not installed")


def _patch_answers(monkeypatch, answers: list[str], cache_path):
    pending = list(answers)

    def fake_generate(prompt: str, model: str) -> str:
        return pending.pop(0)

    monkeypatch.setattr(verifier, "CACHE_PATH", cache_path)
    monkeypatch.setattr(verifier, "_ollama_generate", fake_generate)


def test_lower_threshold_keeps_one_of_three_yes(monkeypatch, tmp_path) -> None:
    _patch_answers(monkeypatch, ["yes", "no", "no"], tmp_path / "cache.jsonl")
    default = verifier.verify("dinner with Meera", "person", "Meera")
    assert default["keep"] is False
    assert default["confidence"] == pytest.approx(1 / 3)
    relaxed = verifier.verify(
        "dinner with Meera", "person", "Meera", min_confidence=0.33
    )
    assert relaxed["keep"] is True
    assert relaxed["confidence"] == pytest.approx(1 / 3)


def test_default_threshold_equals_config(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    def fake_generate(prompt: str, model: str) -> str:
        calls.append(prompt)
        return "yes"

    monkeypatch.setattr(verifier, "CACHE_PATH", tmp_path / "cache.jsonl")
    monkeypatch.setattr(verifier, "_ollama_generate", fake_generate)
    plain = verifier.verify("I am Jewish", "religious", "Jewish")
    explicit = verifier.verify(
        "I am Jewish", "religious", "Jewish",
        min_confidence=VERIFIER_MIN_CONFIDENCE,
    )
    assert plain == explicit == {"keep": True, "confidence": 1.0}
    assert len(calls) == 3


def test_extraction_keeps_at_least_as_many_at_lower_thresholds(monkeypatch) -> None:
    _require_spacy_model()
    scores = {"girlfriend": 2 / 3, "Lisbon": 1.0}

    def accept_by_score(caption: str, attribute_type: str, text: str, **kwargs):
        confidence = scores.get(text, 1 / 3)
        threshold = (
            VERIFIER_MIN_CONFIDENCE
            if kwargs.get("min_confidence") is None
            else kwargs["min_confidence"]
        )
        return {"keep": round(confidence, 2) >= threshold, "confidence": confidence}

    monkeypatch.setattr(verifier, "verify", accept_by_score)
    posts = [
        {
            "post_id": "p1",
            "timestamp": "2024-03-12T12:00:00",
            "caption_text": "my girlfriend Miriam in Lisbon",
            "location_tag": None,
            "source": "posts",
        }
    ]
    counts = [
        len(extract_attributes(posts, use_verifier=True, min_confidence=threshold))
        for threshold in (0.33, 0.67, 1.0)
    ]
    assert counts[0] >= counts[1] >= counts[2]
    assert counts[0] > counts[2]

    default_rows = extract_attributes(posts, use_verifier=True)
    explicit_rows = extract_attributes(
        posts, use_verifier=True, min_confidence=VERIFIER_MIN_CONFIDENCE
    )
    assert default_rows == explicit_rows
    assert len(default_rows) == counts[1]
    assert [row["evidence_text"] for row in default_rows] != []


def test_eval_script_defaults_unchanged(monkeypatch) -> None:
    _require_spacy_model()
    eval_module = _load_eval_module()
    seen: list[dict] = []

    def fake_extract(posts, **kwargs):
        seen.append(kwargs)
        return []

    cases = [{"id": "c1", "caption": "my girlfriend", "expected": []}]
    counts_off, _ = eval_module.score_cases(cases, fake_extract, False, None)
    counts_on, _ = eval_module.score_cases(cases, fake_extract, True, 0.33)
    assert seen == [{"use_verifier": False}, {"use_verifier": True, "min_confidence": 0.33}]
    assert counts_off["overall"] == {"tp": 0, "fp": 0, "fn": 0}
    assert counts_on["overall"] == {"tp": 0, "fp": 0, "fn": 0}

    # CLI without flags: verifier off, threshold left at the config default.
    monkeypatch.setattr(eval_module.sys, "argv", ["eval_classifier.py"])
    monkeypatch.setattr(eval_module, "load_cases", lambda path: cases)
    captured_cli: list[dict] = []
    monkeypatch.setattr(
        eval_module, "score_cases",
        lambda cases, extract, use_verifier, min_confidence: (
            captured_cli.append(
                {"use_verifier": use_verifier, "min_confidence": min_confidence}
            ) or ({"overall": {"tp": 0, "fp": 0, "fn": 0}}, [])
        ),
    )
    monkeypatch.setattr(eval_module, "print_table", lambda counts: None)
    assert eval_module.main() == 0
    assert captured_cli == [{"use_verifier": False, "min_confidence": None}]
