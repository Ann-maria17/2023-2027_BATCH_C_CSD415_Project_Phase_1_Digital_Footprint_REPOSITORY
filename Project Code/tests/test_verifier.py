"""Local verifier vote, cache, and the off-by-default extraction path."""

from __future__ import annotations

import json

import pytest

from digital_footprint import verifier
from digital_footprint.extraction import extract_attributes
from digital_footprint.verifier import verify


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
    return pending


def test_two_of_three_yes_votes_keep(monkeypatch, tmp_path) -> None:
    _patch_answers(monkeypatch, ["yes", "no", "Yes."], tmp_path / "cache.jsonl")
    result = verify("dinner with Meera", "person", "Meera")
    assert result["keep"] is True
    assert result["confidence"] == pytest.approx(2 / 3)


def test_one_of_three_yes_votes_drop(monkeypatch, tmp_path) -> None:
    _patch_answers(monkeypatch, ["yes", "no", "maybe"], tmp_path / "cache.jsonl")
    result = verify("dinner with Meera", "person", "Meera")
    assert result["keep"] is False
    assert result["confidence"] == pytest.approx(1 / 3)


def test_unparseable_answer_counts_as_no(monkeypatch, tmp_path) -> None:
    _patch_answers(monkeypatch, ["perhaps", "yes", "yes"], tmp_path / "cache.jsonl")
    result = verify("I am divorced", "relationship", "divorced")
    assert result["keep"] is True
    assert result["confidence"] == pytest.approx(2 / 3)


def test_cache_avoids_a_second_call(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    def fake_generate(prompt: str, model: str) -> str:
        calls.append(prompt)
        return "yes"

    monkeypatch.setattr(verifier, "CACHE_PATH", tmp_path / "nested" / "cache.jsonl")
    monkeypatch.setattr(verifier, "_ollama_generate", fake_generate)
    first = verify("I am Jewish", "religious", "Jewish")
    second = verify("I am Jewish", "religious", "Jewish")
    assert first == second
    assert first["keep"] is True
    assert len(calls) == 3
    stored = (tmp_path / "nested" / "cache.jsonl").read_text(encoding="utf-8")
    row = json.loads(stored.strip())
    assert row["answers"] == ["yes", "yes", "yes"]


def test_email_phone_and_address_are_never_sent(monkeypatch) -> None:
    def fail_generate(prompt: str, model: str) -> str:
        raise AssertionError(prompt)

    monkeypatch.setattr(verifier, "_ollama_generate", fail_generate)
    for kind, text in (
        ("email", "ada@example.com"),
        ("phone", "+91 98765 43210"),
        ("address", "12 Baker Street"),
    ):
        result = verify("reach ada@example.com", kind, text)
        assert result == {"keep": True, "confidence": 1.0}


def test_verifier_drops_rejected_candidates_and_keeps_contacts(monkeypatch, tmp_path) -> None:
    _require_spacy_model()
    seen: list[str] = []

    def reject(caption: str, attribute_type: str, text: str) -> dict:
        seen.append(attribute_type)
        return {"keep": False, "confidence": 0.0}

    monkeypatch.setattr(verifier, "verify", reject)
    posts = [
        {
            "post_id": "p1",
            "timestamp": "2024-03-12T12:00:00",
            "caption_text": "my girlfriend ada@example.com or +91 98765 43210",
            "location_tag": "12 Baker Street",
            "source": "posts",
        }
    ]
    rows = extract_attributes(posts, use_verifier=True)
    kinds = {row["attribute_type"] for row in rows}
    assert "relationship" not in kinds
    assert {"email", "phone", "address"} <= kinds
    assert "email" not in seen
    assert "phone" not in seen
    assert "address" not in seen
    assert "relationship" in seen


def test_kept_candidate_uses_verifier_confidence(monkeypatch) -> None:
    _require_spacy_model()

    def accept(caption: str, attribute_type: str, text: str) -> dict:
        return {"keep": True, "confidence": 2 / 3}

    monkeypatch.setattr(verifier, "verify", accept)
    posts = [
        {
            "post_id": "p1",
            "timestamp": "2024-03-12T12:00:00",
            "caption_text": "my girlfriend",
            "location_tag": None,
            "source": "posts",
        }
    ]
    rows = extract_attributes(posts, use_verifier=True)
    relationship = [row for row in rows if row["attribute_type"] == "relationship"]
    assert relationship
    assert relationship[0]["confidence"] == pytest.approx(2 / 3)


def test_verifier_off_matches_default_extraction() -> None:
    _require_spacy_model()
    posts = [
        {
            "post_id": "p1",
            "timestamp": "2024-03-12T12:00:00",
            "caption_text": "my girlfriend in Lisbon",
            "location_tag": "12 Baker Street",
            "source": "posts",
        }
    ]
    assert extract_attributes(posts) == extract_attributes(posts, use_verifier=False)


def test_ollama_request_is_deterministic(monkeypatch) -> None:
    captured: dict = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"response": "no"}'

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _Response()

    monkeypatch.setattr(verifier.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(verifier, "CACHE_PATH", verifier.CACHE_PATH)
    text = verifier._ollama_generate("Answer yes or no.", "qwen2.5:3b")
    assert text == "no"
    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["timeout"] == 20
    assert captured["body"]["stream"] is False
    assert captured["body"]["options"]["temperature"] == 0
    assert captured["body"]["options"]["seed"] == 0
