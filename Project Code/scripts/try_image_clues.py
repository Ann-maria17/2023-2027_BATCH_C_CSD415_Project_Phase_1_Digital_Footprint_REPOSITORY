"""Experiment: can CLIP spot risky clues in photos? Changes nothing in the app.

Usage: python scripts/try_image_clues.py PATH_TO_PHOTO_FOLDER
"""

import sys
import time
from pathlib import Path

from transformers import pipeline

LABELS = [
    "a photo of an ID card",
    "a photo of a person in a school or work uniform",
    "a photo of a house name board or house number",
    "a photo of a vehicle number plate",
    "a photo of a recognisable landmark",
    "an ordinary everyday photo",
]


def main() -> int:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print(__doc__)
        return 1
    classify = pipeline(
        "zero-shot-image-classification", model="openai/clip-vit-base-patch32"
    )
    for path in sorted(Path(sys.argv[1]).iterdir()):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        start = time.time()
        try:
            top = classify(str(path), candidate_labels=LABELS)[:2]
        except Exception as exc:
            print(f"{path.name}: skipped ({type(exc).__name__})")
            continue
        scores = " | ".join(f"{r['label']} {r['score']:.2f}" for r in top)
        print(f"{path.name}: {scores}  ({time.time() - start:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
