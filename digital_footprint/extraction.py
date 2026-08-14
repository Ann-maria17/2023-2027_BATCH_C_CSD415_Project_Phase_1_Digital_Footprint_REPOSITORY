"""Attribute extraction from normalized post captions (text only, no images)."""

from __future__ import annotations

import re
from typing import Any

import spacy

from digital_footprint.config import KEYWORD_LISTS

# Compiled once at import time.
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d[\d\s.-]{6,14}\d"
)

_NLP: spacy.Language | None = None


def _get_nlp() -> spacy.Language:
    """Lazy-load spaCy model (en_core_web_sm)."""
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError as exc:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' is not installed. "
                "Run: python -m spacy download en_core_web_sm"
            ) from exc
    return _NLP


def _make_record(
    attribute_type: str,
    evidence_text: str,
    source_post_id: str,
    timestamp: Any,
) -> dict[str, Any]:
    return {
        "attribute_type": attribute_type,
        "evidence_text": evidence_text,
        "source_post_id": source_post_id,
        "timestamp": timestamp,
    }


def _match_keywords(caption: str, attribute_type: str, keywords: list[str]) -> list[str]:
    """Case-insensitive phrase matching; longer phrases are checked first."""
    caption_lower = caption.lower()
    matches: list[str] = []
    for keyword in sorted(keywords, key=len, reverse=True):
        if keyword.lower() in caption_lower:
            matches.append(keyword)
    return matches


def extract_attributes(posts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Extract privacy-relevant attributes from post captions.

    Maps to the base paper's attribute-identification step. Uses spaCy NER
    (GPE/LOC, PERSON), regex (email, phone), keyword classifiers, and
    location tags from export metadata as address evidence.

    Each finding is stored as:
        {attribute_type, evidence_text, source_post_id, timestamp}.
    """
    nlp = _get_nlp()
    instances: list[dict[str, Any]] = []

    for post in posts:
        post_id = post.get("post_id", "unknown")
        timestamp = post.get("timestamp")
        caption = post.get("caption_text") or ""

        location_tag = post.get("location_tag")
        if location_tag:
            instances.append(
                _make_record("address", location_tag, post_id, timestamp)
            )

        if not caption:
            continue

        doc = nlp(caption)
        for ent in doc.ents:
            if ent.label_ in ("GPE", "LOC"):
                instances.append(
                    _make_record("gpe_loc", ent.text, post_id, timestamp)
                )
            elif ent.label_ == "PERSON":
                instances.append(
                    _make_record("person", ent.text, post_id, timestamp)
                )

        for match in EMAIL_PATTERN.finditer(caption):
            instances.append(
                _make_record("email", match.group(), post_id, timestamp)
            )

        for match in PHONE_PATTERN.finditer(caption):
            phone = match.group().strip()
            if len(re.sub(r"\D", "", phone)) >= 7:
                instances.append(
                    _make_record("phone", phone, post_id, timestamp)
                )

        for attribute_type, keywords in KEYWORD_LISTS.items():
            for matched_phrase in _match_keywords(caption, attribute_type, keywords):
                instances.append(
                    _make_record(
                        attribute_type, matched_phrase, post_id, timestamp
                    )
                )

    return instances
