"""Tests for the optional model classifier and caption-level metric (all model calls mocked)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from digital_footprint import model_classifier

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "scripts" / "eval_classifier.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_classifier", EVAL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class FakeNLI:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[str] = []

    def __call__(self, caption, **kwargs):
        self.calls.append(caption)
        labels = list(model_classifier.HYPOTHESES.values())
        return {
            "labels": labels,
            "scores": [
                self.scores.get(kind, 0.0)
                for kind in model_classifier.HYPOTHESES
            ],
        }


class FakeNER:
    def __init__(self, entities: list[dict]) -> None:
        self.entities = entities
        self.calls: list[str] = []

    def __call__(self, caption):
        self.calls.append(caption)
        return list(self.entities)


@pytest.fixture
def mocked(monkeypatch, tmp_path):
    cache_file = tmp_path / "model_cache.jsonl"
    monkeypatch.setattr(model_classifier, "CACHE_PATH", cache_file)
    monkeypatch.setattr(model_classifier, "_CACHE", None)

    def setup(scores=None, entities=None):
        nli = FakeNLI(scores or {})
        ner = FakeNER(entities or [])
        monkeypatch.setattr(model_classifier, "_get_nli", lambda: nli)
        monkeypatch.setattr(model_classifier, "_get_ner", lambda: ner)
        return nli, ner

    return setup, cache_file


def test_thresholds_filter_findings(mocked) -> None:
    setup, _ = mocked
    setup(
        scores={
            "relationship": 0.75,
            "religious": 0.2,
            "political": 0.9,
            "workplace": 0.5,
        }
    )
    findings = model_classifier.classify("some caption")
    types = {item["type"] for item in findings}
    assert types == {"relationship", "political"}

    findings = model_classifier.classify(
        "some caption", thresholds={"political": 0.95, "workplace": 0.4}
    )
    types = {item["type"] for item in findings}
    assert types == {"relationship", "workplace"}


def test_evidence_text_is_caption_trimmed_to_80_chars(mocked) -> None:
    setup, _ = mocked
    setup(scores={"relationship": 0.9})
    caption = "  " + "a" * 120 + "  "
    findings = model_classifier.classify(caption)
    relationship = [f for f in findings if f["type"] == "relationship"]
    assert relationship
    assert relationship[0]["text"] == ("a" * 120)[:80]
    assert len(relationship[0]["text"]) == 80


def test_ner_ignores_org_and_misc_and_drops_letterless_entities(mocked) -> None:
    setup, _ = mocked
    setup(
        entities=[
            {"entity_group": "PER", "word": "Alice", "score": 0.95},
            {"entity_group": "LOC", "word": "Paris", "score": 0.9},
            {"entity_group": "ORG", "word": "Acme", "score": 0.99},
            {"entity_group": "MISC", "word": "Foo", "score": 0.99},
            {"entity_group": "PER", "word": "123", "score": 0.99},
            {"entity_group": "PER", "word": "\U0001f600", "score": 0.99},
            {"entity_group": "PER", "word": "LowScore", "score": 0.5},
        ]
    )
    findings = model_classifier.classify("caption")
    assert {(f["type"], f["text"]) for f in findings} == {
        ("person", "Alice"),
        ("gpe_loc", "Paris"),
    }


def test_email_phone_address_pass_through(mocked) -> None:
    setup, _ = mocked
    setup()
    findings = model_classifier.classify(
        "mail me@example.com or call +44 7700 900123",
        location_tag="London",
    )
    found = {(f["type"], f["text"]) for f in findings}
    assert ("address", "London") in found
    assert ("email", "me@example.com") in found
    assert ("phone", "+44 7700 900123") in found


def test_cache_avoids_a_second_model_call(mocked) -> None:
    setup, cache_file = mocked
    nli, ner = setup(scores={"relationship": 0.9})
    caption = "I am married"

    first = model_classifier.classify(caption)
    second = model_classifier.classify(caption)
    assert first == second
    assert len(nli.calls) == 1
    assert len(ner.calls) == 1
    assert cache_file.exists()

    # A fresh in-memory cache still loads the saved row and skips the models.
    model_classifier._CACHE = None
    third = model_classifier.classify(caption)
    assert third == first
    assert len(nli.calls) == 1
    assert len(ner.calls) == 1


def test_cache_key_includes_model_names(mocked, monkeypatch) -> None:
    setup, _ = mocked
    nli, _ner = setup(scores={"relationship": 0.9})
    caption = "I am married"

    model_classifier.classify(caption)
    assert len(nli.calls) == 1

    monkeypatch.setenv("DF_NLI_MODEL", "other/model")
    model_classifier.classify(caption)
    assert len(nli.calls) == 2


def test_caption_level_counts_two_detections_as_one_prediction() -> None:
    eval_module = _load_eval_module()
    cases = [
        {
            "id": "c1",
            "caption": "married and engaged",
            "expected": [
                {"type": "relationship", "text": "married"},
                {"type": "relationship", "text": "engaged"},
            ],
            "note": "",
        },
        {
            "id": "c2",
            "caption": "nothing here",
            "expected": [{"type": "person", "text": "Bob"}],
            "note": "",
        },
    ]
    detections = {
        "c1": [
            {"attribute_type": "relationship", "evidence_text": "married"},
            {"attribute_type": "relationship", "evidence_text": "engaged"},
        ],
        "c2": [
            {"attribute_type": "relationship", "evidence_text": "x"},
            {"attribute_type": "relationship", "evidence_text": "y"},
        ],
    }
    counts, mistakes = eval_module.score_cases(
        cases, lambda case: detections[case["id"]], level="caption"
    )
    assert counts["relationship"] == {"tp": 1, "fp": 1, "fn": 0}
    assert counts["overall"] == {"tp": 1, "fp": 1, "fn": 1}
    assert any(line.startswith("FP c2") and "predicted" in line for line in mistakes)
    assert any(line.startswith("FN c2") and "expected" in line for line in mistakes)


def test_extract_attributes_is_unchanged_without_new_module() -> None:
    code = (
        "import sys\n"
        "from digital_footprint.extraction import extract_attributes\n"
        "assert 'digital_footprint.model_classifier' not in sys.modules\n"
        "assert 'transformers' not in sys.modules\n"
        "rows = extract_attributes([{'post_id': 'p1', 'caption_text': 'I am married', "
        "'timestamp': None, 'source': 'posts'}])\n"
        "assert any(r['attribute_type'] == 'relationship' for r in rows)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
