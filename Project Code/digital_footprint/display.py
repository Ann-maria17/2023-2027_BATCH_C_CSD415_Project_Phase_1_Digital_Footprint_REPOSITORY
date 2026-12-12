"""Plain-language labels and safe preview helpers for reports."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any

from digital_footprint.extraction import EMAIL_PATTERN, find_phones

ATTRIBUTE_LABELS = {
    "email": "Email address",
    "phone": "Phone number",
    "address": "Address or tagged location",
    "gpe_loc": "Place names",
    "person": "Names of people",
    "relationship": "Relationship status",
    "religious": "Religious affiliation",
    "political": "Political views",
    "workplace": "Workplace",
}

SOURCE_LABELS = {
    "posts": "Post",
    "profile_photos": "Profile photo",
    "stories": "Story",
    "comments": "Comment",
}

SOURCE_PLURALS = {
    "posts": "posts",
    "profile_photos": "profile photos",
    "stories": "stories",
    "comments": "comments",
}

# Highest urgency among a post's attributes wins.
URGENCY_BY_ATTRIBUTE = {
    "phone": "fix_now",
    "email": "fix_now",
    "address": "fix_now",
    "relationship": "review",
    "religious": "review",
    "political": "review",
    "workplace": "review",
    "person": "optional",
    "gpe_loc": "optional",
}

URGENCY_LABELS = {
    "fix_now": "Fix now",
    "review": "Review",
    "optional": "Optional",
}

URGENCY_RANK = {
    "fix_now": 0,
    "review": 1,
    "optional": 2,
}

HEADLINE_PHRASES = {
    "phone": "your phone number",
    "email": "your email address",
    "address": "the location tag",
    "relationship": "your relationship status",
    "religious": "your religious details",
    "political": "your political views",
    "workplace": "where you work",
    "person": "names of people",
    "gpe_loc": "place names",
}

SNIPPET_WIDTH = 200

_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_EXPOSURE_LABELS = {
    4: "Anyone can see it",
    3: "Friends of friends",
    2: "Friends only",
    1: "Only you",
}


def _humanize(key: Any) -> str:
    text = "" if key is None else str(key)
    cleaned = text.replace("_", " ").strip()
    if not cleaned:
        return text
    return cleaned[:1].upper() + cleaned[1:]


def attribute_label(key: Any) -> str:
    """Return a plain-language attribute name; unknown keys are humanized."""
    if key in ATTRIBUTE_LABELS:
        return ATTRIBUTE_LABELS[key]
    return _humanize(key)


def source_label(key: Any) -> str:
    """Return a plain-language source name; unknown keys are humanized."""
    if key in SOURCE_LABELS:
        return SOURCE_LABELS[key]
    return _humanize(key)


def sensitivity_label(weight: Any) -> str:
    """Map a Table 2 weight to High / Medium / Low."""
    try:
        value = float(weight)
    except (TypeError, ValueError):
        return "Low"
    if value >= 0.7:
        return "High"
    if value >= 0.4:
        return "Medium"
    return "Low"


def exposure_label(accessibility: Any) -> str:
    """Map a 1–4 accessibility value to who can see the content."""
    try:
        level = int(round(float(accessibility)))
    except (TypeError, ValueError):
        return _humanize(accessibility)
    return _EXPOSURE_LABELS.get(level, _humanize(accessibility))


def mask_evidence(attribute_type: Any, text: Any) -> str:
    """Mask an email or phone; other evidence is returned unchanged."""
    raw = "" if text is None else str(text)
    kind = "" if attribute_type is None else str(attribute_type)
    if kind == "email":
        if "@" not in raw:
            return raw
        local, domain = raw.rsplit("@", 1)
        return f"{local[:2]}***@{domain}"
    if kind == "phone":
        return _mask_phone(raw)
    return raw


def _mask_phone(text: str) -> str:
    digit_indexes = [index for index, char in enumerate(text) if char.isdigit()]
    if len(digit_indexes) <= 4:
        return text
    keep = set(digit_indexes[:2] + digit_indexes[-2:])
    chars: list[str] = []
    for index, char in enumerate(text):
        if char.isdigit() and index not in keep:
            chars.append("*")
        else:
            chars.append(char)
    return "".join(chars)


def mask_text(text: Any) -> str:
    """Mask every email and phone number inside free text."""
    raw = "" if text is None else str(text)
    if not raw:
        return raw

    spans: list[tuple[int, int, str]] = []
    for match in EMAIL_PATTERN.finditer(raw):
        spans.append(
            (match.start(), match.end(), mask_evidence("email", match.group()))
        )
    occupied = [(start, end) for start, end, _ in spans]
    search_from = 0
    for phone in find_phones(raw):
        start = raw.find(phone, search_from)
        if start < 0:
            start = raw.find(phone)
        if start < 0:
            continue
        end = start + len(phone)
        search_from = end
        if any(start < existing_end and end > existing_start for existing_start, existing_end in occupied):
            continue
        spans.append((start, end, mask_evidence("phone", phone)))
        occupied.append((start, end))

    spans.sort(key=lambda item: item[0], reverse=True)
    masked = raw
    for start, end, replacement in spans:
        masked = masked[:start] + replacement + masked[end:]
    return masked


def _format_dt(dt: datetime, with_time: bool = False) -> str:
    date = f"{dt.day} {_MONTHS[dt.month - 1]} {dt.year}"
    if not with_time:
        return date
    hour = dt.hour % 12 or 12
    suffix = "am" if dt.hour < 12 else "pm"
    return f"{date}, {hour}:{dt.minute:02d} {suffix}"


def _from_epoch(value: float) -> datetime:
    seconds = value / 1000.0 if abs(value) >= 1e12 else value
    return datetime.fromtimestamp(seconds, tz=timezone.utc)


def friendly_date(timestamp: Any) -> str | None:
    """
    Format a timestamp as '12 Mar 2024' or '12 Mar 2024, 3:45 pm'.

    Time is included when the timestamp contains a time of day. Date-only
    values stay date-only. Accepts ISO strings, epoch seconds (int or
    numeric string), datetime objects, and strings like 'Mar 12, 2024 3:45 pm'.
    Returns None for missing or unparsed values. Never raises.
    """
    try:
        if timestamp is None:
            return None
        if isinstance(timestamp, datetime):
            has_time = not (
                timestamp.hour == 0 and timestamp.minute == 0 and timestamp.second == 0
            )
            return _format_dt(timestamp, with_time=has_time)
        if isinstance(timestamp, bool):
            return None
        if isinstance(timestamp, (int, float)):
            return _format_dt(_from_epoch(float(timestamp)), with_time=True)

        text = str(timestamp).strip()
        if not text:
            return None
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            return _format_dt(_from_epoch(float(text)), with_time=True)

        iso = text.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(iso)
            has_time = bool(re.search(r"T|\d:\d{2}", text))
            return _format_dt(parsed, with_time=has_time)
        except ValueError:
            pass

        padded = re.sub(r"\b(\d):(\d{2})\b", r"0\1:\2", text)
        padded = re.sub(
            r"\b(am|pm)\b", lambda match: match.group(1).upper(), padded, flags=re.I
        )
        time_formats = (
            "%b %d, %Y %I:%M %p",
            "%b %d, %Y %I:%M:%S %p",
            "%B %d, %Y %I:%M %p",
            "%b %d, %Y %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
        )
        date_formats = (
            "%b %d, %Y",
            "%B %d, %Y",
            "%d %b %Y",
            "%Y-%m-%d",
        )
        for fmt in time_formats:
            try:
                return _format_dt(datetime.strptime(padded, fmt), with_time=True)
            except ValueError:
                continue
        for fmt in date_formats:
            try:
                return _format_dt(datetime.strptime(padded, fmt), with_time=False)
            except ValueError:
                continue
        return None
    except Exception:
        return None


def post_title(
    source: Any,
    display_date: Any,
    index: Any,
    total: Any,
) -> str:
    """Build a short identifiable title for a flagged post."""
    label = source_label(source)
    if display_date:
        return f"{label}, {display_date}"
    try:
        index_n = int(index)
        total_n = int(total)
    except (TypeError, ValueError):
        index_n, total_n = 1, 1
    return f"{label} {index_n} of {total_n} in this export"


def preview_caption(text: Any, limit: int = 120) -> str | None:
    """Collapse whitespace and return the first `limit` characters, or None."""
    if text is None:
        return None
    collapsed = " ".join(str(text).split())
    if not collapsed:
        return None
    if len(collapsed) > limit:
        return collapsed[:limit] + "..."
    return collapsed


def highlight_preview(preview: Any, evidence_texts: Any) -> str:
    """
    HTML-escape the preview, then wrap evidence strings in <mark>.

    Emails and phones are masked before matching. Never raises.
    """
    try:
        source = "" if preview is None else str(preview)
        escaped = html.escape(source)
        needles: list[str] = []
        for raw in evidence_texts or []:
            snippet = mask_text("" if raw is None else str(raw))
            if len(snippet) > 60:
                snippet = snippet[:60]
            needle = html.escape(snippet)
            if needle:
                needles.append(needle)
        needles = sorted(set(needles), key=len, reverse=True)
        highlighted = escaped
        for needle in needles:
            highlighted = re.sub(
                re.escape(needle),
                lambda match: f"<mark>{match.group(0)}</mark>",
                highlighted,
                flags=re.IGNORECASE,
            )
        return highlighted
    except Exception:
        return html.escape("" if preview is None else str(preview))


def source_ordinals(
    posts: list[dict[str, Any]] | None,
    post_rows: list[dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    """Map post_id to a 1-based (index, total) counted within that source."""
    sequence: list[tuple[str, str]]
    if posts:
        sequence = [
            (str(post.get("post_id", "")), str(post.get("source", "posts")))
            for post in posts
        ]
    else:
        sequence = [
            (str(row.get("post_id", "")), str(row.get("source", "posts")))
            for row in post_rows
        ]

    totals: dict[str, int] = {}
    for _, source in sequence:
        totals[source] = totals.get(source, 0) + 1

    ordinals: dict[str, tuple[int, int]] = {}
    seen: dict[str, int] = {}
    for post_id, source in sequence:
        seen[source] = seen.get(source, 0) + 1
        ordinals[post_id] = (seen[source], totals[source])
    return ordinals


def evidence_snippets(evidence: Any, limit: int = 5, width: int = 60) -> list[str]:
    """Masked, truncated evidence strings for a post card."""
    snippets: list[str] = []
    try:
        items = list(evidence or [])
    except TypeError:
        return snippets
    for item in items[:limit]:
        if isinstance(item, dict):
            raw = item.get("evidence_text", "")
            kind = item.get("attribute_type") or item.get("attribute")
        else:
            raw = item
            kind = None
        text = mask_evidence(kind, raw) if kind in {"email", "phone"} else mask_text(raw)
        if len(text) > width:
            text = text[:width] + "..."
        if text:
            snippets.append(text)
    return snippets


def attribute_urgency(attribute: Any) -> str:
    """Return fix_now, review, or optional for one attribute type."""
    key = "" if attribute is None else str(attribute)
    return URGENCY_BY_ATTRIBUTE.get(key, "optional")


def post_urgency(attributes: Any) -> str:
    """Highest urgency among a post's attributes (Fix now > Review > Optional)."""
    try:
        items = [item for item in (attributes or []) if item is not None]
    except TypeError:
        return "optional"
    if not items:
        return "optional"
    return min(
        (attribute_urgency(item) for item in items),
        key=lambda item: URGENCY_RANK[item],
    )


def headline_attributes(attributes: Any) -> tuple[list[str], list[str]]:
    """Split attributes into the two highest-sensitivity ones and the rest."""
    from digital_footprint.config import SENSITIVITY_WEIGHTS

    try:
        items = [str(item) for item in (attributes or []) if item is not None]
    except TypeError:
        return [], []
    ordered = sorted(
        items,
        key=lambda item: (-float(SENSITIVITY_WEIGHTS.get(item, 0.0)), item),
    )
    return ordered[:2], ordered[2:]


def post_headline(attributes: Any) -> str:
    """Fixed-text headline for a post from its (up to) two top attributes."""
    top, _ = headline_attributes(attributes)
    if not top:
        return "Review this post"
    urgency = post_urgency(attributes)
    prefix = "Consider removing" if urgency == "optional" else "Remove"
    phrases = [
        HEADLINE_PHRASES.get(item, attribute_label(item).lower()) for item in top
    ]
    if len(phrases) == 1:
        return f"{prefix} {phrases[0]}"
    return f"{prefix} {phrases[0]} and {phrases[1]}"


def also_found_line(attributes: Any) -> str | None:
    """Labels for attributes that did not make the headline, or None."""
    _, rest = headline_attributes(attributes)
    if not rest:
        return None
    labels = [attribute_label(item) for item in rest]
    return "Also found: " + ", ".join(labels)


def where_to_find(
    source: Any,
    display_date: Any,
    index: Any,
    total: Any,
) -> str:
    """Muted locator line: type, date/time, or export position if undated."""
    label = source_label(source)
    if display_date:
        return f"{label} · {display_date}"
    key = "" if source is None else str(source)
    plural = SOURCE_PLURALS.get(key) or (label.lower() + "s")
    try:
        index_n = int(index)
        total_n = int(total)
    except (TypeError, ValueError):
        index_n, total_n = 1, 1
    return (
        f"{label} · no date in your export · #{index_n} of {total_n} {plural} "
        "in your export"
    )


def _first_match_index(text: str, needles: list[str]) -> int | None:
    earliest: int | None = None
    lowered = text.lower()
    for needle in needles:
        if not needle:
            continue
        found = lowered.find(needle.lower())
        if found < 0:
            continue
        if earliest is None or found < earliest:
            earliest = found
    return earliest


def _snippet_window(text: str, match_start: int | None, width: int = SNIPPET_WIDTH) -> str:
    length = len(text)
    if length <= width:
        return text
    if match_start is None or match_start < width:
        snippet = text[:width]
        return snippet + ("..." if length > width else "")
    half = width // 2
    left = max(0, match_start - half)
    right = min(length, left + width)
    left = max(0, right - width)
    snippet = text[left:right]
    if left > 0:
        snippet = "..." + snippet
    if right < length:
        snippet = snippet + "..."
    return snippet


def caption_snippet_html(
    caption: Any,
    evidence_texts: Any,
    location_tag: Any = None,
) -> str:
    """
    Masked, escaped caption snippet with evidence wrapped in <mark>.

    Location-tag-only posts use 'Tagged location: {value}'. Empty caption
    and tag become 'No caption'. Never raises.
    """
    try:
        caption_text = "" if caption is None else str(caption)
        collapsed = " ".join(caption_text.split())
        tag = "" if location_tag is None else str(location_tag)
        needles: list[str] = []
        for raw in evidence_texts or []:
            piece = mask_text("" if raw is None else str(raw))
            if piece:
                needles.append(piece)
        if tag:
            masked_tag = mask_text(tag)
            if masked_tag:
                needles.append(masked_tag)

        if not collapsed:
            if tag:
                masked_tag = mask_text(tag)
                return highlight_preview(f"Tagged location: {masked_tag}", [masked_tag])
            return html.escape("No caption")

        masked = mask_text(collapsed)
        start = _first_match_index(masked, needles)
        window = _snippet_window(masked, start)
        return highlight_preview(window, needles)
    except Exception:
        return html.escape("No caption")


def finding_chips(
    evidence: Any,
    attributes: Any = None,
    location_tag: Any = None,
    limit: int = 6,
    value_width: int = 40,
) -> list[str]:
    """Escaped 'Label: masked value' chips for findings on a post card."""
    chips: list[str] = []
    try:
        items = list(evidence or [])
        attr_list = [str(item) for item in (attributes or []) if item is not None]
        tag = "" if location_tag is None else str(location_tag)
        unused = list(attr_list)
        for item in items:
            if len(chips) >= limit:
                break
            if isinstance(item, dict):
                raw = item.get("evidence_text", "")
                kind = item.get("attribute_type") or item.get("attribute")
            else:
                raw = item
                kind = None
            text = "" if raw is None else str(raw)
            if not kind:
                kind = _infer_finding_kind(text, unused, tag)
            if kind in unused:
                unused.remove(kind)
            masked = (
                mask_evidence(kind, text)
                if kind in {"email", "phone"}
                else mask_text(text)
            )
            collapsed = " ".join(masked.split())
            if len(collapsed) > value_width:
                collapsed = collapsed[:value_width] + "..."
            if not collapsed:
                continue
            label = attribute_label(kind) if kind else "Found"
            chips.append(html.escape(f"{label}: {collapsed}"))
        return chips
    except Exception:
        return chips


def _infer_finding_kind(text: str, attributes: list[str], location_tag: str) -> str | None:
    attr_set = set(attributes)
    if "email" in attr_set and ("@" in text or EMAIL_PATTERN.search(text)):
        return "email"
    if "phone" in attr_set:
        try:
            if find_phones(text):
                return "phone"
        except Exception:
            pass
    if "address" in attr_set and location_tag and (
        text == location_tag or location_tag in text
    ):
        return "address"
    if attributes:
        return attributes[0]
    return None


def build_post_cards(post_rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """View-models for flagged posts, sorted by urgency then contribution."""
    cards: list[dict[str, Any]] = []
    for row in post_rows or []:
        attributes = list(row.get("attributes") or [])
        evidence_texts: list[Any] = []
        for item in row.get("evidence") or []:
            if isinstance(item, dict):
                evidence_texts.append(item.get("evidence_text"))
            else:
                evidence_texts.append(item)
        urgency = post_urgency(attributes)
        cards.append(
            {
                "urgency": urgency,
                "urgency_label": URGENCY_LABELS[urgency],
                "headline": post_headline(attributes),
                "where": where_to_find(
                    row.get("source"),
                    row.get("display_date"),
                    row.get("source_index"),
                    row.get("source_total"),
                ),
                "snippet_html": caption_snippet_html(
                    row.get("caption_text"),
                    evidence_texts,
                    row.get("location_tag"),
                ),
                "file_name": row.get("post_id") or "",
                "findings": finding_chips(
                    row.get("evidence"),
                    attributes,
                    row.get("location_tag"),
                ),
                "also_found": also_found_line(attributes),
                "attributed_contribution": float(
                    row.get("attributed_contribution") or 0.0
                ),
                "post_id": row.get("post_id") or "",
            }
        )
    cards.sort(
        key=lambda card: (
            URGENCY_RANK[card["urgency"]],
            -card["attributed_contribution"],
            card["post_id"],
        )
    )
    return cards
