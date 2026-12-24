"""Lazy EasyOCR support for images linked from whitelisted HTML files.

The reader loads once, on first use. Images and OCR text are never logged or
saved to disk; callers read images from a temporary folder that is deleted
after OCR finishes.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

_READER: Any = None
_READER_LOCK = threading.Lock()


def _get_reader() -> Any:
    """Load the English EasyOCR reader once, on first use."""
    global _READER
    if _READER is None:
        with _READER_LOCK:
            if _READER is None:
                import easyocr

                _READER = easyocr.Reader(["en"], gpu=False)
    return _READER


def read_text(image_path: str | Path) -> str | None:
    """Return OCR text for one image, or None on any error. Never logs."""
    try:
        results = _get_reader().readtext(str(image_path))
    except Exception:
        return None
    parts: list[str] = []
    for item in results or []:
        try:
            text = item[1]
        except Exception:
            continue
        if text:
            parts.append(str(text))
    return "\n".join(parts) if parts else None


def attach_ocr_text(
    posts: list[dict[str, Any]],
    path_for_ref: Callable[[str], Path | None],
) -> None:
    """
    OCR every image linked to each post and store the text in ocr_text.

    A missing or failing image is skipped. The existing post_id is unchanged.
    """
    for post in posts:
        texts: list[str] = []
        for ref in post.get("image_refs") or []:
            try:
                path = path_for_ref(ref)
                if path is None or not Path(path).is_file():
                    continue
                text = read_text(path)
            except Exception:
                continue
            if text:
                texts.append(text)
        if texts:
            post["ocr_text"] = "\n".join(texts)
