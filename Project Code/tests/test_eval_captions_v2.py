"""Validation of the larger synthetic evaluation set."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

V2_PATH = Path(__file__).resolve().parent / "data" / "eval_captions_v2.jsonl"

TYPES = {
    "email",
    "phone",
    "address",
    "gpe_loc",
    "person",
    "relationship",
    "religious",
    "political",
    "workplace",
}
SPLITS = {"dev", "test"}


def _load_rows() -> list[dict]:
    rows: list[dict] = []
    with V2_PATH.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"line {line_no} is not valid JSON: {exc}") from exc
            rows.append(row)
    return rows


def test_every_row_has_valid_fields() -> None:
    rows = _load_rows()
    assert rows, "evaluation set is empty"
    seen_ids: set[str] = set()
    for row in rows:
        row_id = row.get("id")
        assert isinstance(row_id, str) and row_id.strip(), f"bad id: {row!r}"
        assert row_id not in seen_ids, f"duplicate id: {row_id}"
        seen_ids.add(row_id)

        assert row.get("split") in SPLITS, f"{row_id}: bad split {row.get('split')!r}"

        caption = row.get("caption")
        assert isinstance(caption, str) and caption.strip(), f"{row_id}: bad caption"

        assert isinstance(row.get("note"), str), f"{row_id}: bad note"

        expected = row.get("expected")
        assert isinstance(expected, list), f"{row_id}: expected must be a list"
        haystack = " ".join(
            [caption, str(row.get("location_tag") or "")]
        ).lower()
        for item in expected:
            assert isinstance(item, dict), f"{row_id}: expected item must be an object"
            assert item.get("type") in TYPES, f"{row_id}: unknown type {item.get('type')!r}"
            text = item.get("text")
            assert isinstance(text, str) and text.strip(), f"{row_id}: bad text {text!r}"
            assert text.lower() in haystack, (
                f"{row_id}: gold text {text!r} is not in the caption or location tag"
            )


def test_each_type_has_at_least_six_positives_per_split() -> None:
    rows = _load_rows()
    counts: dict[str, Counter[str]] = {
        split: Counter() for split in SPLITS
    }
    for row in rows:
        split = row["split"]
        for item in row["expected"]:
            counts[split][item["type"]] += 1
    for split in SPLITS:
        for kind in TYPES:
            assert counts[split][kind] >= 6, (
                f"{split}: type {kind} has only {counts[split][kind]} positives"
            )
