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
    "relationship": 0.9,
    "religious": 0.9,
    "political": 0.9,
    "workplace": 0.9,
}

ProgressCallback = Callable[[int, int], None]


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
    combined = [
        record
        for record in rules_detections
        if record.get("attribute_type") in rule_types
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
                findings = model_classifier.classify(
                    post.get("caption_text") or "",
                    location_tag=post.get("location_tag"),
                    thresholds=MODEL_SCAN_THRESHOLDS,
                    use_cache=False,
                )
                for finding in findings:
                    kind = finding.get("type")
                    if kind not in model_types:
                        continue
                    model_records.append(
                        extraction._make_record(
                            kind,
                            finding.get("text") or "",
                            post.get("post_id", "unknown"),
                            post.get("timestamp"),
                            post.get("source", "unknown"),
                            confidence=float(finding.get("confidence", 1.0)),
                            audience=post.get("audience"),
                        )
                    )
                report(index)
    except Exception:
        # Never mix a partial model run with the rules.
        all_records = extraction.extract_attributes(posts)
        report(total)
        return all_records, "rules"

    return combined + model_records, "hybrid"
