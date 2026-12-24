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
_PHONE_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:\+[\s.-]*)?"
    r"(?:\(?\d+\)?[\s.-]*)+"
    r"(?![A-Za-z0-9])"
)

_STREET = (
    r"(?:road|rd|street|st|lane|nagar|colony|avenue|drive|grove|court|villa|"
    r"gardens?|junction|view|row)\b"
)
# Words that show a number is a duration or distance, not a house number.
_NOT_NAME = r"(?!(?:km|kms|hours?|hrs?|mins?|minutes?|days?|more|long)\b)"
_NUMBERED_ADDRESS = re.compile(
    r"(?<![\w:.])\d{1,4}[A-Za-z]?(?:/\d+)?,?\s+"
    r"(?:" + _NOT_NAME + r"[A-Za-z]+\s+){1,3}" + _STREET +
    r"(?:,\s*(?:[A-Za-z]+\s+){0,2}" + _STREET + r")?",
    re.IGNORECASE,
)
# No number: needs a cue that it is the writer's own home.
_HOME_ADDRESS = re.compile(
    r"(?i:\b(?:my (?:house|home|place|flat)|our (?:house|home|place|flat)|"
    r"i live|we live|i stay|we stay|we're|we are))\b[^.!?]{0,40}?"
    r"\b((?:[A-Z][A-Za-z]*\s+){1,3}(?i:" + _STREET + r"))"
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
    source: str,
    *,
    modality: str = "caption",
    confidence: float = 1.0,
    audience: str | None = None,
) -> dict[str, Any]:
    return {
        "attribute_type": attribute_type,
        "evidence_text": evidence_text,
        "source_post_id": source_post_id,
        "timestamp": timestamp,
        "source": source,
        "modality": modality,
        "confidence": confidence,
        "audience": audience,
    }


def _match_keywords(caption: str, attribute_type: str, keywords: list[str]) -> list[str]:
    """Whole-word/phrase matching; longer phrases are checked first."""
    matches: list[str] = []
    for keyword in sorted(keywords, key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
        if re.search(pattern, caption, flags=re.IGNORECASE):
            matches.append(keyword)
    return matches


def _looks_like_datetime(candidate: str) -> bool:
    compact = candidate.strip()
    if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", compact):
        return True
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", compact):
        return True
    if re.fullmatch(r"\d{1,2}-\d{1,2}-\d{4}", compact):
        return True
    if re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?", compact):
        return True
    if ":" in compact:
        return True
    tokens = re.findall(r"\d+", compact)
    year_like = any(len(token) == 4 and token.startswith(("19", "20")) for token in tokens)
    if year_like and len(tokens) >= 2 and all(len(token) <= 4 for token in tokens):
        return True
    return False


def _is_valid_phone(candidate: str) -> bool:
    compact = candidate.strip(" .-")
    if not compact:
        return False
    if re.search(r"[^\d+\s.\-()]", compact):
        return False
    if compact.count("(") > 1 or compact.count(")") > 1:
        return False
    if compact.count("(") != compact.count(")"):
        return False
    if _looks_like_datetime(compact):
        return False
    digits = re.sub(r"\D", "", compact)
    digit_count = len(digits)
    starts_with_plus = compact.startswith("+")
    if 10 <= digit_count <= 13:
        return True
    if 7 <= digit_count <= 9 and starts_with_plus:
        return True
    return False


def find_phones(text: str) -> list[str]:
    """Return phone numbers in text, skipping dates, times, and emails."""
    masked = EMAIL_PATTERN.sub(lambda match: " " * len(match.group()), text)
    found: list[str] = []
    for match in _PHONE_CANDIDATE.finditer(masked):
        candidate = match.group().strip()
        if _is_valid_phone(candidate):
            found.append(candidate)
    return found


def find_addresses(text: str) -> list[str]:
    """Street addresses typed in a caption."""
    found = [match.group() for match in _NUMBERED_ADDRESS.finditer(text)]
    for match in _HOME_ADDRESS.finditer(text):
        street = match.group(1)
        if not any(street in item for item in found):
            found.append(street)
    return found


def _extract_from_text(
    text: str,
    *,
    nlp: Any,
    post_id: str,
    timestamp: Any,
    source: str,
    audience: str | None,
    modality: str,
    location_tag: str | None,
) -> list[dict[str, Any]]:
    """Run all caption detectors on one text block."""
    records: list[dict[str, Any]] = []
    for address in find_addresses(text):
        # The location tag may already hold the same address.
        if location_tag and address.lower() in location_tag.lower():
            continue
        records.append(
            _make_record(
                "address",
                address,
                post_id,
                timestamp,
                source,
                modality=modality,
                confidence=1.0,
                audience=audience,
            )
        )

    doc = nlp(text)
    for ent in doc.ents:
        # en_core_web_sm exposes no per-entity score; confidence is a
        # placeholder for the later model.
        if ent.label_ in ("GPE", "LOC"):
            records.append(
                _make_record(
                    "gpe_loc",
                    ent.text,
                    post_id,
                    timestamp,
                    source,
                    modality=modality,
                    confidence=1.0,
                    audience=audience,
                )
            )
        elif ent.label_ == "PERSON":
            records.append(
                _make_record(
                    "person",
                    ent.text,
                    post_id,
                    timestamp,
                    source,
                    modality=modality,
                    confidence=1.0,
                    audience=audience,
                )
            )

    for match in EMAIL_PATTERN.finditer(text):
        records.append(
            _make_record(
                "email",
                match.group(),
                post_id,
                timestamp,
                source,
                modality=modality,
                confidence=1.0,
                audience=audience,
            )
        )

    for phone in find_phones(text):
        records.append(
            _make_record(
                "phone",
                phone,
                post_id,
                timestamp,
                source,
                modality=modality,
                confidence=1.0,
                audience=audience,
            )
        )

    for attribute_type, keywords in KEYWORD_LISTS.items():
        for matched_phrase in _match_keywords(text, attribute_type, keywords):
            records.append(
                _make_record(
                    attribute_type,
                    matched_phrase,
                    post_id,
                    timestamp,
                    source,
                    modality=modality,
                    confidence=1.0,
                    audience=audience,
                )
            )

    return records


def extract_attributes(
    posts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Extract privacy-relevant attributes from post captions and OCR text.

    Maps to the base paper's attribute-identification step. Uses spaCy NER
    (GPE/LOC, PERSON), regex (email, phone), keyword classifiers, and
    location tags from export metadata as address evidence.

    OCR text uses modality="ocr" and the same post_id. A finding already made
    from the caption in the same post is not added again.

    Each finding is stored as:
        {attribute_type, evidence_text, source_post_id, timestamp, source,
         modality, confidence, audience}.
    """
    nlp = _get_nlp()
    instances: list[dict[str, Any]] = []

    for post in posts:
        post_id = post.get("post_id", "unknown")
        timestamp = post.get("timestamp")
        caption = post.get("caption_text") or ""
        source = post.get("source", "unknown")
        audience = post.get("audience")
        location_tag = post.get("location_tag")

        if location_tag:
            instances.append(
                _make_record(
                    "address",
                    location_tag,
                    post_id,
                    timestamp,
                    source,
                    confidence=1.0,
                    audience=audience,
                )
            )

        if caption:
            instances.extend(
                _extract_from_text(
                    caption,
                    nlp=nlp,
                    post_id=post_id,
                    timestamp=timestamp,
                    source=source,
                    audience=audience,
                    modality="caption",
                    location_tag=location_tag,
                )
            )

        ocr_text = post.get("ocr_text") or ""
        if ocr_text:
            seen = {
                (
                    record["attribute_type"],
                    str(record.get("evidence_text", "")).strip().casefold(),
                )
                for record in instances
                if record.get("source_post_id") == post_id
            }
            for record in _extract_from_text(
                ocr_text,
                nlp=nlp,
                post_id=post_id,
                timestamp=timestamp,
                source=source,
                audience=audience,
                modality="ocr",
                location_tag=location_tag,
            ):
                key = (
                    record["attribute_type"],
                    str(record.get("evidence_text", "")).strip().casefold(),
                )
                if key in seen:
                    continue
                seen.add(key)
                instances.append(record)

        # Image clues use modality="object". They are deduped by type per
        # post here; hybrid.run_hybrid removes duplicates after the rules,
        # models and object results are combined.
        clue_type_seen: set[str] = set()
        for clue in post.get("object_clues") or []:
            kind = clue.get("attribute_type")
            if not kind or kind in clue_type_seen:
                continue
            clue_type_seen.add(kind)
            instances.append(
                _make_record(
                    kind,
                    clue.get("label") or kind,
                    post_id,
                    timestamp,
                    source,
                    modality="object",
                    confidence=float(clue.get("score", 1.0)),
                    audience=audience,
                )
            )

    return instances