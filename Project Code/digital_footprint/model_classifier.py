"""Optional model-based caption classifier for evaluation.

Not used by the web app or by extract_attributes. Models load lazily and once.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from digital_footprint.config import MODEL_THRESHOLDS, NER_MIN_SCORE
from digital_footprint.extraction import EMAIL_PATTERN, find_phones

DEFAULT_NLI_MODEL = "facebook/bart-large-mnli"
DEFAULT_NER_MODEL = "dslim/bert-base-NER"

HYPOTHESES = {
    "relationship": "The writer says they are in a relationship, engaged, married or divorced.",
    "religious": "The writer says they follow or practise a religion.",
    "political": "The writer states their own political views or who they vote for.",
    "workplace": "The writer says where they work or study.",
}
HYPOTHESIS_TO_TYPE = {text: kind for kind, text in HYPOTHESES.items()}

NER_LABELS = {"PER": "person", "LOC": "gpe_loc"}

CACHE_PATH = Path(__file__).resolve().parents[1] / "output" / "model_cache.jsonl"

_NLI: Any = None
_NER: Any = None
_CACHE: dict[tuple[str, str, str], dict[str, Any]] | None = None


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
    nli_model: str, ner_model: str, caption: str, entry: dict[str, Any]
) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "nli_model": nli_model,
                        "ner_model": ner_model,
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


def _get_raw(caption: str) -> dict[str, Any]:
    nli_model = _nli_model_name()
    ner_model = _ner_model_name()
    cache = _load_cache()
    key = (nli_model, ner_model, caption)
    if key in cache:
        return cache[key]

    nli_result = _get_nli()(
        caption,
        candidate_labels=list(HYPOTHESES.values()),
        multi_label=True,
        hypothesis_template="{}",
    )
    if isinstance(nli_result, list):
        nli_result = nli_result[0] if nli_result else {}
    nli_scores: dict[str, float] = {}
    for label, score in zip(
        nli_result.get("labels") or [], nli_result.get("scores") or []
    ):
        kind = HYPOTHESIS_TO_TYPE.get(label)
        if kind is None and label in HYPOTHESES:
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
    cache[key] = entry
    _write_cache(nli_model, ner_model, caption, entry)
    return entry


def classify(
    caption: str,
    *,
    location_tag: str | None = None,
    thresholds: dict[str, float] | None = None,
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

    raw = _get_raw(text)

    evidence = text.strip()[:80]
    for kind in HYPOTHESES:
        score = raw["nli_scores"].get(kind)
        if score is None:
            continue
        if score >= limits.get(kind, 0.7):
            findings.append(
                {"type": kind, "text": evidence, "confidence": float(score)}
            )

    for entity in raw["ner"]:
        kind = NER_LABELS.get(entity.get("entity_group") or "")
        if kind is None:
            continue
        word = entity.get("word") or ""
        if float(entity.get("score") or 0.0) < NER_MIN_SCORE:
            continue
        if not re.search(r"[A-Za-z]", word):
            continue
        findings.append(
            {"type": kind, "text": word, "confidence": float(entity.get("score") or 0.0)}
        )

    for match in EMAIL_PATTERN.finditer(text):
        findings.append({"type": "email", "text": match.group(), "confidence": 1.0})

    for phone in find_phones(text):
        findings.append({"type": "phone", "text": phone, "confidence": 1.0})

    return findings
