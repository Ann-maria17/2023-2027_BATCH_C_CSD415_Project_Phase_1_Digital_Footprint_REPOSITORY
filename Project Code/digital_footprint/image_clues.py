"""Lazy CLIP image clues for post images.

The CLIP pipeline loads once, on first use. Images and results are never
logged or saved to disk; callers read images from a temporary folder that is
deleted after OCR and image clues finish. If the model fails, the scan goes
on without clues.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from digital_footprint import config

_CLASSIFIER: Any = None
_LOAD_FAILED = False
_LOAD_LOCK = threading.Lock()
_CLASSIFY_LOCK = threading.Lock()


def _get_classifier() -> Any:
    """Load the CLIP pipeline once, on first use. Return None on failure."""
    global _CLASSIFIER, _LOAD_FAILED
    if _CLASSIFIER is not None:
        return _CLASSIFIER
    if _LOAD_FAILED:
        return None
    with _LOAD_LOCK:
        if _CLASSIFIER is None and not _LOAD_FAILED:
            try:
                from transformers import pipeline

                _CLASSIFIER = pipeline(
                    "zero-shot-image-classification",
                    model=config.IMAGE_CLUE_MODEL,
                )
            except Exception:
                _LOAD_FAILED = True
                return None
    return _CLASSIFIER


def clue_for(label: Any, score: Any) -> dict[str, Any] | None:
    """Map one top label and score to a clue, or None if rejected/ignored."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        return None
    if value < config.IMAGE_CLUE_ACCEPT_SCORE:
        return None
    text = str(label)
    if text in config.IMAGE_CLUE_ATTRIBUTE_BY_LABEL:
        return {
            "attribute_type": config.IMAGE_CLUE_ATTRIBUTE_BY_LABEL[text],
            "label": text,
            "score": value,
        }
    if text in config.IMAGE_CLUE_WARNING_BY_LABEL:
        return {
            "warning": config.IMAGE_CLUE_WARNING_BY_LABEL[text],
            "label": text,
            "score": value,
        }
    return None


def classify_image(image_path: str | Path) -> dict[str, Any] | None:
    """Classify one image and return an accepted clue, or None on any error."""
    try:
        classifier = _get_classifier()
        if classifier is None:
            return None
        with _CLASSIFY_LOCK:
            results = classifier(
                str(image_path),
                candidate_labels=list(config.IMAGE_CLUE_LABELS),
            )
        if not results:
            return None
        top = max(results, key=lambda item: float(item.get("score", 0.0)))
        label = top.get("label")
        if label is None:
            return None
        return clue_for(label, top.get("score", 0.0))
    except Exception:
        return None


def attach_image_clues(
    posts: list[dict[str, Any]],
    path_for_ref: Callable[[str], Path | None],
) -> None:
    """
    Run CLIP on each image linked to a post and store accepted clues in memory.

    object_clues holds scored clue types (one per type per post, best score).
    image_warnings holds warning-only clues (ID card, number plate).
    A missing or failing image is skipped. Never logs or writes files.
    """
    for post in posts:
        clues_by_type: dict[str, dict[str, Any]] = {}
        warnings: list[str] = []
        for ref in post.get("image_refs") or []:
            try:
                path = path_for_ref(ref)
                if path is None or not Path(path).is_file():
                    continue
                clue = classify_image(path)
            except Exception:
                continue
            if not clue:
                continue
            kind = clue.get("attribute_type")
            if kind:
                previous = clues_by_type.get(kind)
                if previous is None or float(clue.get("score", 0.0)) > float(
                    previous.get("score", 0.0)
                ):
                    clues_by_type[kind] = clue
            warning = clue.get("warning")
            if warning and warning not in warnings:
                warnings.append(warning)
        if clues_by_type:
            post["object_clues"] = list(clues_by_type.values())
        if warnings:
            post["image_warnings"] = warnings
