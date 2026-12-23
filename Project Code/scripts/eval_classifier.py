#!/usr/bin/env python3
"""Score the current caption classifier against a small labelled set.

Usage:
    python scripts/eval_classifier.py
    python scripts/eval_classifier.py --data tests/data/eval_captions.jsonl
    python scripts/eval_classifier.py --data tests/data/eval_captions_v2.jsonl --split dev
    python scripts/eval_classifier.py --classifier models --level caption
    python scripts/eval_classifier.py --classifier models --sweep-threshold
"""

from __future__ import annotations

import argparse
import json
import sys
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
SWEEP_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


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


def parse_thresholds(values: list[str] | None) -> dict[str, float]:
    overrides: dict[str, float] = {}
    for raw in values or []:
        if "=" not in raw:
            raise ValueError(f"threshold must be NAME=VALUE, got: {raw!r}")
        name, value = raw.split("=", 1)
        name = name.strip()
        if name not in TYPES:
            raise ValueError(f"unknown type in threshold: {name!r}")
        try:
            number = float(value)
        except ValueError as exc:
            raise ValueError(f"bad threshold value: {value!r}") from exc
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"threshold must be between 0 and 1: {raw!r}")
        overrides[name] = number
    return overrides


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


def print_sweep(rows: list[tuple[float, dict[str, dict[str, int]]]]) -> None:
    header = (
        f"{'threshold':<10} {'overall P':>9} {'overall R':>9} {'overall F1':>10}  "
        + " ".join(f"{name:>12}" for name in TYPES)
    )
    print(header)
    print("-" * len(header))
    for threshold, counts in rows:
        overall = counts["overall"]
        precision = ratio(overall["tp"], overall["tp"] + overall["fp"])
        recall = ratio(overall["tp"], overall["tp"] + overall["fn"])
        f1 = f1_score(precision, recall)
        per_type = []
        for name in TYPES:
            cell = counts[name]
            p = ratio(cell["tp"], cell["tp"] + cell["fp"])
            r = ratio(cell["tp"], cell["tp"] + cell["fn"])
            per_type.append(f"{f1_score(p, r):12.3f}")
        print(
            f"{threshold:<10.2f} {precision:9.3f} {recall:9.3f} {f1:10.3f}  "
            + " ".join(per_type)
        )


def score_cases(
    cases: list[dict], detect, level: str = "span"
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
            detections = detect(case)
        except RuntimeError:
            raise
        except Exception as exc:
            detections = []
            mistakes.append(f"ERROR {case_id}\t{caption}\t{exc}\t{note}")

        if level == "caption":
            gold_types = {item.get("type") for item in expected}
            pred_types = {
                pred.get("attribute_type")
                for pred in detections
                if pred.get("attribute_type")
            }
            for kind in TYPES:
                in_gold = kind in gold_types
                in_pred = kind in pred_types
                if in_gold and in_pred:
                    counts[kind]["tp"] += 1
                    counts["overall"]["tp"] += 1
                elif in_gold:
                    counts[kind]["fn"] += 1
                    counts["overall"]["fn"] += 1
                    mistakes.append(
                        f"FN {case_id}\t{caption}\t{kind}\texpected\t{note}"
                    )
                elif in_pred:
                    counts[kind]["fp"] += 1
                    counts["overall"]["fp"] += 1
                    mistakes.append(
                        f"FP {case_id}\t{caption}\t{kind}\tpredicted\t{note}"
                    )
            continue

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
            mistakes.append(
                f"FP {case_id}\t{caption}\t{kind}\t{text}\t{note}"
            )
        for gold in missing:
            kind = gold.get("type") or "unknown"
            text = gold.get("text") or ""
            if kind in counts:
                counts[kind]["fn"] += 1
            counts["overall"]["fn"] += 1
            mistakes.append(
                f"FN {case_id}\t{caption}\t{kind}\t{text}\t{note}"
            )

    return counts, mistakes


def detect_with_models(case: dict, thresholds: dict[str, float], classifier) -> list[dict]:
    post = as_post(case)
    findings = classifier.classify(
        post["caption_text"],
        location_tag=post.get("location_tag"),
        thresholds=thresholds,
    )
    return [
        {
            "attribute_type": finding.get("type"),
            "evidence_text": finding.get("text"),
            "confidence": finding.get("confidence", 1.0),
            "source_post_id": post["post_id"],
        }
        for finding in findings
        if finding.get("type")
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="JSONL labelled captions",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="all",
        help="Evaluate only rows from this split (default: all)",
    )
    parser.add_argument(
        "--classifier",
        choices=("rules", "models"),
        default="rules",
        help="rules: keyword and spaCy extractor (default); models: optional model classifier",
    )
    parser.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override MODEL_THRESHOLDS for one type (repeatable, models only)",
    )
    parser.add_argument(
        "--sweep-threshold",
        action="store_true",
        help="With --classifier models, try thresholds 0.5 to 0.9 and print one table",
    )
    parser.add_argument(
        "--level",
        choices=("span", "caption"),
        default="span",
        help="span: match each expected text (default); caption: one hit per caption and type",
    )
    args = parser.parse_args()

    try:
        overrides = parse_thresholds(args.threshold)
    except ValueError as exc:
        parser.error(str(exc))
    if overrides and args.classifier != "models":
        parser.error("--threshold needs --classifier models")
    if args.sweep_threshold and args.classifier != "models":
        parser.error("--sweep-threshold needs --classifier models")

    if args.classifier == "rules":
        try:
            from digital_footprint.extraction import extract_attributes
        except Exception as exc:
            print(f"Could not import extract_attributes: {exc}", file=sys.stderr)
            return 1
    else:
        try:
            from digital_footprint import model_classifier
            from digital_footprint.config import MODEL_THRESHOLDS
        except Exception as exc:
            print(f"Could not import model classifier: {exc}", file=sys.stderr)
            return 1

    try:
        cases = load_cases(args.data)
    except Exception as exc:
        print(f"Could not read {args.data}: {exc}", file=sys.stderr)
        return 1

    if args.split != "all":
        cases = [case for case in cases if case.get("split") == args.split]

    try:
        if args.classifier == "rules":
            def detect(case: dict) -> list[dict]:
                return extract_attributes([as_post(case)])
        else:
            base = dict(MODEL_THRESHOLDS)
            base.update(overrides)

            if args.sweep_threshold:
                rows: list[tuple[float, dict[str, dict[str, int]]]] = []
                for value in SWEEP_THRESHOLDS:
                    thresholds = dict(base)
                    for kind in model_classifier.HYPOTHESES:
                        thresholds[kind] = value
                    counts, _mistakes = score_cases(
                        cases,
                        lambda case, t=thresholds: detect_with_models(
                            case, t, model_classifier
                        ),
                        args.level,
                    )
                    rows.append((value, counts))
                print_sweep(rows)
                return 0

            def detect(case: dict) -> list[dict]:
                return detect_with_models(case, base, model_classifier)

        counts, mistakes = score_cases(cases, detect, args.level)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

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


if __name__ == "__main__":
    raise SystemExit(main())
