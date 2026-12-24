"""Optional model-based caption classifier for evaluation.

Used by scripts/eval_classifier.py (cached) and safe for the web app with
use_cache=False. Models load lazily and once.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from digital_footprint import config
from digital_footprint.config import MODEL_THRESHOLDS, NER_MIN_SCORE
from digital_footprint.extraction import EMAIL_PATTERN, find_addresses, find_phones

DEFAULT_NLI_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
DEFAULT_NER_MODEL = "dslim/bert-base-NER"

# Alias for callers that read this module. Wording lives in config.HYPOTHESES.
HYPOTHESES = config.HYPOTHESES

NER_LABELS = {"PER": "person", "LOC": "gpe_loc"}
STREET_END = re.compile(r"\b(?:road|rd|street|st|lane|avenue)\.?$", re.IGNORECASE)

CACHE_PATH = Path(__file__).resolve().parents[1] / "output" / "model_cache.jsonl"

_NLI: Any = None
_NER: Any = None
_CACHE: dict[tuple[Any, ...], dict[str, Any]] | None = None


def _hypotheses_key() -> str:
    """Stable text of the current hypothesis wording, used in the cache key."""
    return json.dumps(config.HYPOTHESES, sort_keys=True, ensure_ascii=False)


def _nli_model_name() -> str:
    return os.environ.get("DF_NLI_MODEL") or DEFAULT_NLI_MODEL


def _ner_model_name() -> str:
    return os.environ.get("DF_NER_MODEL") or DEFAULT_NER_MODEL


def _missing_dependencies(exc: Exception) -> RuntimeError:
    return RuntimeError(
        "The model classifier needs transformers and torch. "
        "Install them with: pip install transformers torch"
    )


def _get_nli() -> Any:
    """Lazy-load the zero-shot pipeline once."""
    global _NLI
    if _NLI is None:
        try:
            from transformers import pipeline
        except Exception as exc:
            raise _missing_dependencies(exc) from exc
        _NLI = pipeline("zero-shot-classification", model=_nli_model_name())
    return _NLI


def _get_ner() -> Any:
    """Lazy-load the token-classification pipeline once."""
    global _NER
    if _NER is None:
        try:
            from transformers import pipeline
        except Exception as exc:
            raise _missing_dependencies(exc) from exc
        _NER = pipeline(
            "token-classification",
            model=_ner_model_name(),
            aggregation_strategy="simple",
        )
    return _NER


def _load_cache() -> dict[tuple[str, str, str], dict[str, Any]]:
    global _CACHE
    if _CACHE is None:
        _CACHE = {}
        try:
            with CACHE_PATH.open(encoding="utf-8") as handle:
                for raw in handle:
                    text = raw.strip()
                    if not text:
                        continue
                    try:
                        row = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    key = (
                        row.get("nli_model"),
                        row.get("ner_model"),
                        row.get("hypotheses"),
                        row.get("caption"),
                    )
                    _CACHE[key] = {
                        "nli_scores": row.get("nli_scores") or {},
                        "ner": row.get("ner") or [],
                    }
        except FileNotFoundError:
            pass
    return _CACHE


def _write_cache(
    nli_model: str,
    ner_model: str,
    hypotheses_key: str,
    caption: str,
    entry: dict[str, Any],
) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "nli_model": nli_model,
                        "ner_model": ner_model,
                        "hypotheses": hypotheses_key,
                        "caption": caption,
                        "nli_scores": entry["nli_scores"],
                        "ner": entry["ner"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    except OSError:
        pass


def _get_raw(caption: str, use_cache: bool = True) -> dict[str, Any]:
    nli_model = _nli_model_name()
    ner_model = _ner_model_name()
    hypotheses = config.HYPOTHESES
    hypotheses_key = _hypotheses_key()
    if not use_cache:
        # Never read or write captions on disk. Ask only about the types the
        # hybrid takes from the models; multi_label scores are independent.
        hypotheses = {
            kind: sentence
            for kind, sentence in hypotheses.items()
            if config.METHOD_BY_TYPE.get(kind) == "models"
        }
    cache = _load_cache() if use_cache else {}
    key = (nli_model, ner_model, hypotheses_key, caption)
    if key in cache:
        return cache[key]

    nli_result = _get_nli()(
        caption,
        candidate_labels=list(hypotheses.values()),
        multi_label=True,
        hypothesis_template="{}",
    )
    if isinstance(nli_result, list):
        nli_result = nli_result[0] if nli_result else {}
    label_to_type = {sentence: kind for kind, sentence in hypotheses.items()}
    nli_scores: dict[str, float] = {}
    for label, score in zip(
        nli_result.get("labels") or [], nli_result.get("scores") or []
    ):
        kind = label_to_type.get(label)
        if kind is None and label in hypotheses:
            kind = label
        if kind is not None:
            nli_scores[kind] = float(score)

    raw_entities: list[dict[str, Any]] = []
    for entity in _get_ner()(caption) or []:
        raw_entities.append(
            {
                "entity_group": entity.get("entity_group") or entity.get("entity"),
                "word": entity.get("word") or "",
                "score": float(entity.get("score") or 0.0),
            }
        )

    entry = {"nli_scores": nli_scores, "ner": raw_entities}
    if use_cache:
        cache[key] = entry
        _write_cache(nli_model, ner_model, hypotheses_key, caption, entry)
    return entry


def _merge_word_pieces(raw_entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join WordPiece pieces like "P" + "##riya" into one full word.

    Pieces with the same entity group join the word before them. The score is
    the mean of the piece scores. A piece with no word before it is dropped.
    """
    merged: list[dict[str, Any]] = []
    counts: list[int] = []
    for entity in raw_entities:
        group = entity.get("entity_group") or entity.get("entity")
        word = str(entity.get("word") or "")
        score = float(entity.get("score") or 0.0)
        if word.startswith("##"):
            if merged and merged[-1].get("entity_group") == group:
                previous = merged[-1]
                previous["word"] = str(previous.get("word") or "") + word[2:]
                count = counts[-1] + 1
                previous["score"] = (
                    float(previous.get("score") or 0.0) * (count - 1) + score
                ) / count
                counts[-1] = count
            continue
        merged.append({"entity_group": group, "word": word, "score": score})
        counts.append(1)
    return merged


def _ner_findings(text: str, raw_entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for entity in _merge_word_pieces(raw_entities):
        kind = NER_LABELS.get(entity.get("entity_group") or "")
        if kind is None:
            continue
        word = entity.get("word") or ""
        if float(entity.get("score") or 0.0) < NER_MIN_SCORE:
            continue
        if not re.search(r"[A-Za-z]", word):
            continue
        if kind == "gpe_loc" and (
            STREET_END.search(word.strip())
            or any(word.lower() in a.lower() for a in find_addresses(text))
        ):
            continue
        findings.append(
            {
                "type": kind,
                "text": word,
                "confidence": float(entity.get("score") or 0.0),
            }
        )
    return findings


def classify_ner(text: str) -> list[dict[str, Any]]:
    """Run only the NER model (person and gpe_loc), not zero-shot."""
    text = text or ""
    if not text.strip():
        return []
    raw_entities: list[dict[str, Any]] = []
    for entity in _get_ner()(text) or []:
        raw_entities.append(
            {
                "entity_group": entity.get("entity_group") or entity.get("entity"),
                "word": entity.get("word") or "",
                "score": float(entity.get("score") or 0.0),
            }
        )
    return _ner_findings(text, raw_entities)


def classify(
    caption: str,
    *,
    location_tag: str | None = None,
    thresholds: dict[str, float] | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Classify one caption. Returns a list of {type, text, confidence}."""
    findings: list[dict[str, Any]] = []
    text = caption or ""
    limits = dict(MODEL_THRESHOLDS)
    if thresholds:
        limits.update(thresholds)

    # Location tags from the post metadata count as address evidence.
    if location_tag:
        findings.append(
            {"type": "address", "text": location_tag, "confidence": 1.0}
        )

    if not text:
        return findings

    raw = _get_raw(text, use_cache=use_cache)

    evidence = text.strip()[:80]
    for kind in config.HYPOTHESES:
        score = raw["nli_scores"].get(kind)
        if score is None:
            continue
        if score >= limits.get(kind, 0.7):
            findings.append(
                {"type": kind, "text": evidence, "confidence": float(score)}
            )

    findings.extend(_ner_findings(text, raw["ner"]))

    for match in EMAIL_PATTERN.finditer(text):
        findings.append({"type": "email", "text": match.group(), "confidence": 1.0})

    for phone in find_phones(text):
        findings.append({"type": "phone", "text": phone, "confidence": 1.0})

    return findings