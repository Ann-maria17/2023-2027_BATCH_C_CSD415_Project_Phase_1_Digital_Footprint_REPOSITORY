"""Tests for the optional model classifier and caption-level metric (all model calls mocked)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from digital_footprint import config, extraction, model_classifier
from digital_footprint.config import METHOD_BY_TYPE, MODEL_THRESHOLDS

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


def test_ner_merges_word_pieces_into_full_word(mocked) -> None:
    setup, _ = mocked
    setup(
        entities=[
            {"entity_group": "PER", "word": "P", "score": 0.99},
            {"entity_group": "PER", "word": "##riya", "score": 0.95},
            {"entity_group": "PER", "word": "R", "score": 0.99},
            {"entity_group": "PER", "word": "##oh", "score": 0.94},
            {"entity_group": "PER", "word": "##an", "score": 0.64},
            {"entity_group": "PER", "word": "Is", "score": 0.99},
            {"entity_group": "LOC", "word": "##ha", "score": 0.99},
        ]
    )
    findings = model_classifier.classify("Priya met Rohan and Ishaan")
    people = [f for f in findings if f["type"] == "person"]
    assert [f["text"] for f in people] == ["Priya", "Rohan", "Is"]
    assert not any("##" in f["text"] for f in findings)
    # Scores are merged: Priya = (0.99 + 0.95) / 2; Rohan = (0.99 + 0.94 + 0.64) / 3.
    assert people[0]["confidence"] == pytest.approx(0.97)
    assert people[1]["confidence"] == pytest.approx((0.99 + 0.94 + 0.64) / 3)

    # The OCR path (classify_ner) uses the same merge.
    setup(
        entities=[
            {"entity_group": "PER", "word": "P", "score": 0.99},
            {"entity_group": "PER", "word": "##riya", "score": 0.95},
        ]
    )
    ocr = model_classifier.classify_ner("Priya works here")
    assert [(f["type"], f["text"]) for f in ocr] == [("person", "Priya")]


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


def test_compare_variants_and_or_bounds() -> None:
    eval_module = _load_eval_module()
    rules_sets = [
        {"relationship", "person"},
        {"person"},
        set(),
        {"email"},
    ]
    models_sets = [
        {"relationship"},
        {"relationship", "person"},
        {"political"},
        {"email"},
    ]
    variants = eval_module.combine_variants(rules_sets, models_sets)
    for index in range(len(rules_sets)):
        both = variants["both"][index]
        either = variants["either"][index]
        assert both <= variants["rules"][index]
        assert both <= variants["models"][index]
        assert either >= variants["rules"][index]
        assert either >= variants["models"][index]
        assert both <= either

    cases = [
        {
            "id": "c1",
            "caption": "cap1",
            "expected": [{"type": "relationship"}, {"type": "person"}],
            "note": "",
        },
        {
            "id": "c2",
            "caption": "cap2",
            "expected": [{"type": "person"}],
            "note": "",
        },
        {
            "id": "c3",
            "caption": "cap3",
            "expected": [{"type": "political"}],
            "note": "",
        },
        {
            "id": "c4",
            "caption": "cap4",
            "expected": [{"type": "email"}],
            "note": "",
        },
    ]

    def make_detect(sets_by_id):
        return lambda case: [
            {"attribute_type": kind} for kind in sets_by_id[case["id"]]
        ]

    rules_by_id = dict(zip(("c1", "c2", "c3", "c4"), rules_sets))
    models_by_id = dict(zip(("c1", "c2", "c3", "c4"), models_sets))
    results = eval_module.compare_captions(
        cases, make_detect(rules_by_id), make_detect(models_by_id)
    )
    assert results["rules"]["overall"] == {"tp": 4, "fp": 0, "fn": 1}
    assert results["models"]["overall"] == {"tp": 4, "fp": 1, "fn": 1}
    assert results["both"]["overall"] == {"tp": 3, "fp": 0, "fn": 2}
    assert results["either"]["overall"] == {"tp": 5, "fp": 1, "fn": 0}


def test_nli_threshold_is_overridden_by_named_threshold() -> None:
    eval_module = _load_eval_module()
    limits = eval_module.build_model_thresholds(
        MODEL_THRESHOLDS,
        model_classifier.HYPOTHESES,
        0.6,
        {"relationship": 0.9},
    )
    assert limits["relationship"] == 0.9
    assert limits["religious"] == 0.6
    assert limits["political"] == 0.6
    assert limits["workplace"] == 0.6

    plain = eval_module.build_model_thresholds(
        MODEL_THRESHOLDS, model_classifier.HYPOTHESES, 0.6, {}
    )
    assert all(plain[kind] == 0.6 for kind in model_classifier.HYPOTHESES)


def test_models_caption_level_prints_mistakes(monkeypatch, capsys, tmp_path) -> None:
    eval_module = _load_eval_module()
    data = tmp_path / "cases.jsonl"
    row = {
        "id": "c1",
        "caption": "I am married",
        "expected": [{"type": "relationship", "text": "married"}],
        "note": "tiny",
    }
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(model_classifier, "classify", lambda caption, **kwargs: [])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_classifier.py",
            "--classifier",
            "models",
            "--level",
            "caption",
            "--data",
            str(data),
        ],
    )
    assert eval_module.main() == 0
    out = capsys.readouterr().out
    assert "Mistakes" in out
    assert "FN c1\tI am married\trelationship\texpected\ttiny" in out


def test_compare_table_prints_all_variants(monkeypatch, capsys, tmp_path) -> None:
    eval_module = _load_eval_module()
    data = tmp_path / "cases.jsonl"
    row = {
        "id": "c1",
        "caption": "I am married",
        "expected": [{"type": "relationship", "text": "married"}],
        "note": "",
    }
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        model_classifier,
        "classify",
        lambda caption, **kwargs: [
            {"type": "relationship", "text": caption, "confidence": 0.9}
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_classifier.py",
            "--compare",
            "--nli-threshold",
            "0.6",
            "--data",
            str(data),
        ],
    )
    assert eval_module.main() == 0
    out = capsys.readouterr().out
    for variant in ("rules", "models", "both", "either"):
        assert f"{variant} F1" in out
    assert "overall" in out


def test_cache_key_changes_with_hypothesis_wording(mocked, monkeypatch) -> None:
    setup, _ = mocked
    nli, _ner = setup(scores={"relationship": 0.9})
    caption = "I am married"

    model_classifier.classify(caption)
    assert len(nli.calls) == 1

    monkeypatch.setitem(
        config.HYPOTHESES,
        "relationship",
        "The writer says they have a partner.",
    )
    model_classifier.classify(caption)
    assert len(nli.calls) == 2


def test_hybrid_takes_each_type_from_its_method() -> None:
    eval_module = _load_eval_module()
    assert METHOD_BY_TYPE["relationship"] == "models"
    assert METHOD_BY_TYPE["workplace"] == "rules"
    assert METHOD_BY_TYPE["person"] == "models"
    assert METHOD_BY_TYPE["political"] == "models"
    case = {"id": "c1", "caption": "cap", "expected": [], "note": ""}
    rules_detections = [
        {"attribute_type": "relationship", "evidence_text": "from-rules"},
        {"attribute_type": "person", "evidence_text": "rules-person"},
        {"attribute_type": "political", "evidence_text": "rules-politics"},
    ]
    models_detections = [
        {"attribute_type": "relationship", "evidence_text": "models-relationship"},
        {"attribute_type": "person", "evidence_text": "from-models"},
        {"attribute_type": "email", "evidence_text": "models-email"},
    ]
    hybrid = eval_module.detect_hybrid(
        case,
        lambda _case: rules_detections,
        lambda _case: models_detections,
        METHOD_BY_TYPE,
    )
    assert hybrid == [
        {"attribute_type": "relationship", "evidence_text": "models-relationship"},
        {"attribute_type": "person", "evidence_text": "from-models"},
    ]


def test_hybrid_cli_prints_mistakes(monkeypatch, capsys, tmp_path) -> None:
    eval_module = _load_eval_module()
    data = tmp_path / "cases.jsonl"
    row = {
        "id": "c1",
        "caption": "I am married",
        "expected": [{"type": "relationship", "text": "I am married"}],
        "note": "tiny",
    }
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        extraction,
        "extract_attributes",
        lambda posts: [
            {
                "attribute_type": "relationship",
                "evidence_text": "I am married",
                "source_post_id": "c1",
            },
            {
                "attribute_type": "person",
                "evidence_text": "rules-person",
                "source_post_id": "c1",
            },
        ],
    )

    def fake_classify(caption, **kwargs):
        return [
            {"type": "relationship", "text": caption, "confidence": 0.9},
            {"type": "political", "text": caption, "confidence": 0.9},
        ]

    monkeypatch.setattr(model_classifier, "classify", fake_classify)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_classifier.py",
            "--classifier",
            "hybrid",
            "--level",
            "caption",
            "--nli-threshold",
            "0.6",
            "--data",
            str(data),
        ],
    )
    assert eval_module.main() == 0
    out = capsys.readouterr().out
    # Person comes from models, but the fake model did not return it.
    assert "\tperson\t" not in out
    # Political comes from models, so the model detection counts.
    assert "FP c1\tI am married\tpolitical\tpredicted\ttiny" in out
    # Relationship comes from models and matches the expected text, so it is a true positive.
    assert "\trelationship\t" not in out
    assert "Mistakes" in out


@pytest.mark.parametrize(
    ("caption", "score", "kept"),
    [
        ("blue mug", 0.6315, False),
        ("blue mug", 0.65, True),
        ("I am married", 0.5, True),
        ("I am married", 0.6499, True),
        ("updating my feed", 0.55, False),
        ("I am married", 0.4999, False),
        ("I am married", 0.9, True),
    ],
)
def test_eval_hybrid_uses_same_relationship_rule_as_web_app(
    monkeypatch, caption, score, kept
) -> None:
    from digital_footprint import hybrid as hybrid_module

    eval_module = _load_eval_module()
    monkeypatch.setattr(extraction, "extract_attributes", lambda posts: [])
    monkeypatch.setattr(
        model_classifier,
        "classify",
        lambda *a, **k: [
            {"type": "relationship", "text": caption, "confidence": score}
        ],
    )
    post = {
        "post_id": "c1",
        "caption_text": caption,
        "timestamp": "2024-03-12T12:00:00",
        "source": "posts",
        "audience": "public",
        "location_tag": None,
    }
    app_records, _ = hybrid_module.run_hybrid([post])
    app_kept = any(r["attribute_type"] == "relationship" for r in app_records)

    case = {"id": "c1", "caption": caption, "expected": [], "note": ""}
    eval_records = eval_module.detect_hybrid(
        case,
        lambda _case: [],
        lambda _case: [
            {"attribute_type": "relationship", "evidence_text": caption, "confidence": score}
        ],
        METHOD_BY_TYPE,
    )
    eval_kept = any(r["attribute_type"] == "relationship" for r in eval_records)
    assert app_kept is kept
    assert eval_kept is kept
    assert hybrid_module.keep_relationship_flag(score, caption) is kept


def test_hybrid_cli_uses_hybrid_scan_thresholds(monkeypatch, capsys, tmp_path) -> None:
    eval_module = _load_eval_module()
    data = tmp_path / "cases.jsonl"
    row = {"id": "c1", "caption": "blue mug", "expected": [], "note": ""}
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")
    seen: dict[str, float] = {}

    def fake_classify(caption, **kwargs):
        seen.update(kwargs.get("thresholds") or {})
        return []

    monkeypatch.setattr(extraction, "extract_attributes", lambda posts: [])
    monkeypatch.setattr(model_classifier, "classify", fake_classify)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_classifier.py",
            "--classifier",
            "hybrid",
            "--data",
            str(data),
            "--threshold",
            "religious=0.95",
            "--threshold",
            "political=0.9",
        ],
    )
    assert eval_module.main() == 0
    assert seen["relationship"] == 0.5
    assert seen["religious"] == 0.95
    assert seen["political"] == 0.9
