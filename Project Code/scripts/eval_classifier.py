#!/usr/bin/env python3
"""Score the current caption classifier against a small labelled set.

Usage:
    python scripts/eval_classifier.py
    python scripts/eval_classifier.py --data tests/data/eval_captions.jsonl
    python scripts/eval_classifier.py --verifier
    python scripts/eval_classifier.py --verifier --min-confidence 0.33
    python scripts/eval_classifier.py --verifier --sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TYPES = (
    "email",
    "phone",
    "address",
    "gpe_loc",
    "person",
    "relationship",
    "religious",
    "political",
    "workplace",
)

DEFAULT_DATA = ROOT / "tests" / "data" / "eval_captions.jsonl"


def texts_match(left: str, right: str) -> bool:
    a = (left or "").lower().strip()
    b = (right or "").lower().strip()
    if not a or not b:
        return False
    return a == b or a in b or b in a


def load_cases(path: Path) -> list[dict]:
    cases: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            row = json.loads(text)
            row.setdefault("id", f"line-{line_no}")
            row.setdefault("caption", "")
            row.setdefault("expected", [])
            row.setdefault("note", "")
            cases.append(row)
    return cases


def as_post(case: dict) -> dict:
    location = case.get("location_tag")
    if location is None:
        for item in case.get("expected") or []:
            if item.get("type") == "address" and item.get("text"):
                location = item["text"]
                break
    return {
        "post_id": case.get("id") or "unknown",
        "timestamp": case.get("timestamp") or "2024-03-12T12:00:00",
        "caption_text": case.get("caption") or "",
        "location_tag": location,
        "source": case.get("source") or "posts",
    }


def pair_detections(
    expected: list[dict], detections: list[dict]
) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    unused = list(detections)
    pairs: list[tuple[dict, dict]] = []
    false_negatives: list[dict] = []
    for gold in expected:
        gold_type = gold.get("type")
        gold_text = gold.get("text") or ""
        match_at = None
        for index, pred in enumerate(unused):
            if pred.get("attribute_type") != gold_type:
                continue
            if texts_match(pred.get("evidence_text") or "", gold_text):
                match_at = index
                break
        if match_at is None:
            false_negatives.append(gold)
        else:
            pairs.append((gold, unused.pop(match_at)))
    return pairs, unused, false_negatives


def ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def f1_score(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def print_table(counts: dict[str, dict[str, int]]) -> None:
    header = f"{'type':<14} {'P':>6} {'R':>6} {'F1':>6} {'TP':>4} {'FP':>4} {'FN':>4}"
    print(header)
    print("-" * len(header))
    for name in list(TYPES) + ["overall"]:
        cell = counts[name]
        precision = ratio(cell["tp"], cell["tp"] + cell["fp"])
        recall = ratio(cell["tp"], cell["tp"] + cell["fn"])
        f1 = f1_score(precision, recall)
        print(
            f"{name:<14} {precision:6.3f} {recall:6.3f} {f1:6.3f} "
            f"{cell['tp']:4d} {cell['fp']:4d} {cell['fn']:4d}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="JSONL labelled captions",
    )
    parser.add_argument(
        "--verifier",
        action="store_true",
        help="Filter person, place, and keyword hits with the local verifier",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="With --verifier: keep threshold for this run (default: config value)",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="With --verifier: compare thresholds 0.33, 0.67 and 1.0 from the cache",
    )
    args = parser.parse_args()
    if args.sweep and not args.verifier:
        parser.error("--sweep needs --verifier")
    if args.min_confidence is not None and not args.verifier:
        parser.error("--min-confidence needs --verifier")
    if args.sweep and args.min_confidence is not None:
        parser.error("--sweep and --min-confidence cannot be used together")

    try:
        from digital_footprint.extraction import extract_attributes
    except Exception as exc:
        print(f"Could not import extract_attributes: {exc}", file=sys.stderr)
        return 1

    try:
        cases = load_cases(args.data)
    except Exception as exc:
        print(f"Could not read {args.data}: {exc}", file=sys.stderr)
        return 1

    if args.sweep:
        return run_sweep(cases, extract_attributes)

    counts, mistakes = score_cases(
        cases, extract_attributes, args.verifier, args.min_confidence
    )

    print_table(counts)
    print()
    print("Mistakes")
    print("--------")
    if not mistakes:
        print("(none)")
    else:
        print("kind id\tcaption\ttype\ttext\tnote")
        for line in mistakes:
            print(line)
    return 0


SWEEP_THRESHOLDS = (0.33, 0.67, 1.0)

_TYPE_LABELS = {
    "email": "email",
    "phone": "phone",
    "address": "addr",
    "gpe_loc": "gpe",
    "person": "pers",
    "relationship": "rel",
    "religious": "relig",
    "political": "polit",
    "workplace": "work",
}


def score_cases(
    cases: list[dict],
    extract_attributes,
    use_verifier: bool,
    min_confidence: float | None = None,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    counts: dict[str, dict[str, int]] = {
        name: {"tp": 0, "fp": 0, "fn": 0} for name in list(TYPES) + ["overall"]
    }
    mistakes: list[str] = []

    for case in cases:
        case_id = str(case.get("id", ""))
        caption = str(case.get("caption") or "")
        note = str(case.get("note") or "")
        expected = [
            item
            for item in (case.get("expected") or [])
            if isinstance(item, dict) and item.get("type")
        ]
        try:
            if min_confidence is None:
                detections = extract_attributes(
                    [as_post(case)], use_verifier=use_verifier
                )
            else:
                detections = extract_attributes(
                    [as_post(case)],
                    use_verifier=use_verifier,
                    min_confidence=min_confidence,
                )
        except RuntimeError:
            raise
        except Exception as exc:
            detections = []
            mistakes.append(f"ERROR {case_id}\t{caption}\t{exc}\t{note}")

        pairs, extra, missing = pair_detections(expected, detections)
        for gold, _pred in pairs:
            kind = gold.get("type") or "unknown"
            if kind in counts:
                counts[kind]["tp"] += 1
            counts["overall"]["tp"] += 1
        for pred in extra:
            kind = pred.get("attribute_type") or "unknown"
            text = pred.get("evidence_text") or ""
            if kind in counts:
                counts[kind]["fp"] += 1
            counts["overall"]["fp"] += 1
            mistakes.append(f"FP {case_id}\t{caption}\t{kind}\t{text}\t{note}")
        for gold in missing:
            kind = gold.get("type") or "unknown"
            text = gold.get("text") or ""
            if kind in counts:
                counts[kind]["fn"] += 1
            counts["overall"]["fn"] += 1
            mistakes.append(f"FN {case_id}\t{caption}\t{kind}\t{text}\t{note}")
    return counts, mistakes


def print_sweep(rows: list[tuple[float, dict[str, dict[str, int]]]]) -> None:
    type_headers = " ".join(f"{_TYPE_LABELS[name]:>5}" for name in TYPES)
    header = (
        f"{'threshold':>9} {'P':>6} {'R':>6} {'F1':>6} "
        f"{'TP':>4} {'FP':>4} {'FN':>4}  {type_headers}"
    )
    print(header)
    print("-" * len(header))
    for threshold, counts in rows:
        cell = counts["overall"]
        precision = ratio(cell["tp"], cell["tp"] + cell["fp"])
        recall = ratio(cell["tp"], cell["tp"] + cell["fn"])
        f1 = f1_score(precision, recall)
        type_cells = " ".join(
            f"{f1_score(ratio(counts[name]['tp'], counts[name]['tp'] + counts[name]['fp']), ratio(counts[name]['tp'], counts[name]['tp'] + counts[name]['fn'])):5.3f}"
            for name in TYPES
        )
        print(
            f"{threshold:9.2f} {precision:6.3f} {recall:6.3f} {f1:6.3f} "
            f"{cell['tp']:4d} {cell['fp']:4d} {cell['fn']:4d}  {type_cells}"
        )


def run_sweep(cases: list[dict], extract_attributes) -> int:
    # Warm the cache once at the strictest bar that needs all answers, then
    # reuse cached answers for the other thresholds (no new model calls).
    rows: list[tuple[float, dict[str, dict[str, int]]]] = []
    for threshold in SWEEP_THRESHOLDS:
        counts, _mistakes = score_cases(
            cases, extract_attributes, True, threshold
        )
        rows.append((threshold, counts))
    print_sweep(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
