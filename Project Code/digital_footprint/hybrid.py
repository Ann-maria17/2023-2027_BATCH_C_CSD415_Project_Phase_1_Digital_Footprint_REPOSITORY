"""Hybrid classifier for the web app.

Uses rules or models per attribute type, as set in config.METHOD_BY_TYPE.
If the models fail to load or fail during a scan, the scan uses the rules
for all types. Captions are never written to disk and never logged.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from digital_footprint import config, extraction, model_classifier

# One model scan at a time; the pipelines are not thread-safe.
_MODEL_LOCK = threading.Lock()

MODEL_SCAN_THRESHOLDS = {
    "relationship": 0.5,
    "religious": 0.95,
    "political": 0.9,
    "workplace": 0.9,
}

# Relationship flags: a high score is enough; a lower score also needs a
# relationship keyword in the same caption. Shared with
# scripts/eval_classifier.py --classifier hybrid so both give one answer.
RELATIONSHIP_HIGH_SCORE = 0.65
RELATIONSHIP_KEYWORD_SCORE = 0.5

ProgressCallback = Callable[[int, int], None]


def keep_relationship_flag(score: float, caption: str) -> bool:
    """Return True if one zero-shot relationship flag stays on a caption."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        return False
    if value >= RELATIONSHIP_HIGH_SCORE:
        return True
    if value < RELATIONSHIP_KEYWORD_SCORE:
        return False
    matches = extraction._match_keywords(
        caption or "", "relationship", config.KEYWORD_LISTS["relationship"]
    )
    return bool(matches)


def run_hybrid(
    posts: list[dict[str, Any]],
    progress: ProgressCallback | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Return (instances, method_used) for the parsed posts.

    progress, if given, is called as progress(done, total).
    """
    method_by_type = config.METHOD_BY_TYPE
    total = len(posts)

    def report(done: int) -> None:
        if progress is not None:
            progress(done, total)

    report(0)
    rules_detections = extraction.extract_attributes(posts)
    rule_types = {
        kind for kind, method in method_by_type.items() if method == "rules"
    }
    zero_shot_types = set(config.HYPOTHESES)
    combined = [
        record
        for record in rules_detections
        if record.get("attribute_type") in rule_types
        or record.get("modality") == "object"
        # OCR text uses keyword rules for zero-shot types, not the model.
        or (
            record.get("modality") == "ocr"
            and record.get("attribute_type") in zero_shot_types
        )
    ]

    model_types = {
        kind for kind, method in method_by_type.items() if method == "models"
    }
    if not model_types:
        report(total)
        return combined, "hybrid"

    model_records: list[dict[str, Any]] = []
    try:
        with _MODEL_LOCK:
            for index, post in enumerate(posts, start=1):
                seen: set[tuple[str, str]] = set()

                def add_records(findings: list[dict[str, Any]], modality: str) -> None:
                    for finding in findings:
                        kind = finding.get("type")
                        if kind not in model_types:
                            continue
                        evidence = finding.get("text") or ""
                        key = (str(kind), str(evidence).strip().casefold())
                        if key in seen:
                            continue
                        seen.add(key)
                        model_records.append(
                            extraction._make_record(
                                kind,
                                evidence,
                                post.get("post_id", "unknown"),
                                post.get("timestamp"),
                                post.get("source", "unknown"),
                                modality=modality,
                                confidence=float(finding.get("confidence", 1.0)),
                                audience=post.get("audience"),
                            )
                        )

                # Zero-shot model types run on the caption only.
                caption = post.get("caption_text") or ""
                caption_findings = model_classifier.classify(
                    caption,
                    location_tag=post.get("location_tag"),
                    thresholds=MODEL_SCAN_THRESHOLDS,
                    use_cache=False,
                )
                caption_findings = [
                    finding
                    for finding in caption_findings
                    if finding.get("type") != "relationship"
                    or keep_relationship_flag(
                        finding.get("confidence", 0.0), caption
                    )
                ]
                add_records(caption_findings, "caption")

                # OCR text uses NER for person and gpe_loc only.
                ocr_text = post.get("ocr_text") or ""
                if ocr_text:
                    add_records(model_classifier.classify_ner(ocr_text), "ocr")
                report(index)
    except Exception:
        # Never mix a partial model run with the rules.
        all_records = extraction.extract_attributes(posts)
        report(total)
        return all_records, "rules"

    # Remove duplicates after rules, models and object results are combined.
    # Text findings: same post, type and text (ignoring case). Two different
    # names or places in one post are both kept. Photo clues: skip one only
    # when that post already has that type.
    deduped: list[dict[str, Any]] = []
    seen_records: set[tuple[Any, Any, str]] = set()
    post_types_seen: set[tuple[Any, Any]] = set()
    for record in combined + model_records:
        post_id = record.get("source_post_id")
        kind = record.get("attribute_type")
        if record.get("modality") == "object":
            if (post_id, kind) in post_types_seen:
                continue
            post_types_seen.add((post_id, kind))
            deduped.append(record)
            continue
        text = str(record.get("evidence_text", "")).strip().casefold()
        key = (post_id, kind, text)
        if key in seen_records:
            continue
        seen_records.add(key)
        post_types_seen.add((post_id, kind))
        deduped.append(record)
    return deduped, "hybrid"
