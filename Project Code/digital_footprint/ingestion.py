"""Ingestion layer: parse Instagram HTML export data into normalized post records."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag

from digital_footprint.config import (
    POST_SOURCE_PATHS,
    SOURCE_BY_PATH,
    WHITELISTED_EXPORT_FILES,
)

# Required primary post source (HTML equivalent of posts_1.json).
POSTS_RELATIVE_PATH = "your_instagram_activity/media/other_content.html"

CAPTION_FIELD_LABELS = frozenset(
    {"caption", "comment", "description", "title", "text"}
)
LOCATION_FIELD_LABELS = frozenset(
    {"location", "location name", "tagged location", "place", "place name"}
)
TIMESTAMP_FIELD_LABELS = frozenset(
    {
        "time",
        "update time",
        "creation time",
        "date taken",
        "timestamp",
        "date",
    }
)

TIMESTAMP_FOOTER_CLASS = "_a6-o"
POST_BLOCK_CLASSES = frozenset({"pam", "_a6-g", "uiBoxWhite"})


def _whitelisted_path(export_dir: Path, relative_path: str) -> Path:
    """Resolve a whitelisted relative path under the export root."""
    return export_dir / relative_path


def discover_whitelisted_files(export_dir: Path) -> dict[str, Path | None]:
    """
    Map each whitelisted export file to its resolved path if it exists.

    Only paths in WHITELISTED_EXPORT_FILES are considered. No other files
    under the export folder are ever opened — this is a deliberate whitelist,
    not a blacklist. Messages and inbox data are out of scope.
    """
    export_dir = Path(export_dir)
    discovered: dict[str, Path | None] = {}
    for relative in WHITELISTED_EXPORT_FILES:
        path = _whitelisted_path(export_dir, relative)
        discovered[relative] = path if path.is_file() else None
    return discovered


def _is_post_block(tag: Tag) -> bool:
    """Return True if a div looks like a top-level Instagram export post block."""
    if tag.name != "div":
        return False
    classes = set(tag.get("class", []))
    return POST_BLOCK_CLASSES.issubset(classes)


def _normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _cell_value(cell: Tag) -> str:
    """Extract human-readable value text from a table cell."""
    nested = cell.find("div")
    if nested:
        return nested.get_text("\n", strip=True)
    return cell.get_text("\n", strip=True)


def _extract_table_fields(block: Tag) -> dict[str, str]:
    """Parse label/value rows from Instagram export tables within a block."""
    fields: dict[str, str] = {}
    for row in block.find_all("tr"):
        cells = row.find_all("td", recursive=False)
        if not cells:
            continue

        label_cell = cells[0]

        # Pattern: <td>Comment<div><div>text</div></div></td>
        direct_label = "".join(label_cell.find_all(string=True, recursive=False)).strip()
        if direct_label and len(cells) == 1:
            value_div = label_cell.find("div")
            value = value_div.get_text("\n", strip=True) if value_div else ""
            if value:
                fields[_normalize_label(direct_label)] = value
            continue

        label = _normalize_label(label_cell.get_text(" ", strip=True))
        if not label:
            continue

        value = ""
        if len(cells) > 1:
            value = _cell_value(cells[1])
        else:
            nested_divs = label_cell.find_all("div", recursive=False)
            if len(nested_divs) >= 2:
                label = _normalize_label(nested_divs[0].get_text(" ", strip=True))
                value = nested_divs[1].get_text("\n", strip=True)

        if label and value:
            fields[label] = value
    return fields


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def _clean_image_reference(value: str) -> str | None:
    """Return a safe relative image path from the HTML, or None."""
    cleaned = value.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith(("/", "#")):
        return None
    if "://" in cleaned or cleaned.lower().startswith(("data:", "javascript:")):
        return None
    cleaned = cleaned.split("?", 1)[0].split("#", 1)[0]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    parts = [part for part in cleaned.split("/") if part]
    if not parts or ".." in parts:
        return None
    if {part.lower() for part in parts} & {"messages", "inbox"}:
        return None
    if not cleaned.lower().endswith(IMAGE_EXTENSIONS):
        return None
    return "/".join(parts)


def _extract_image_references(block: Tag) -> list[str]:
    """Return all safe image references linked from one post block."""
    refs: list[str] = []
    for tag in block.find_all(["a", "img"]):
        for attr in ("href", "src"):
            value = tag.get(attr)
            if not isinstance(value, str):
                continue
            ref = _clean_image_reference(value)
            if ref and ref not in refs:
                refs.append(ref)
    return refs


def _extract_media_reference(block: Tag) -> str | None:
    """Pull a stable media URI from links/images/videos inside a block."""
    for tag in block.find_all(["a", "img", "video"]):
        for attr in ("href", "src"):
            value = tag.get(attr)
            if isinstance(value, str) and value.strip():
                cleaned = value.strip()
                if "media/" in cleaned or cleaned.endswith((".jpg", ".mp4", ".png")):
                    return cleaned
    return None


def _extract_timestamp(block: Tag, fields: dict[str, str]) -> str | None:
    """Find a timestamp from footer divs or known table labels."""
    for label in TIMESTAMP_FIELD_LABELS:
        if label in fields and fields[label]:
            return fields[label]

    footer = block.find("div", class_=TIMESTAMP_FOOTER_CLASS)
    if footer:
        time_tag = footer.find("time")
        if time_tag and time_tag.get("datetime"):
            return str(time_tag["datetime"])
        text = footer.get_text(" ", strip=True)
        if text:
            return text

    return None


def _extract_caption_text(block: Tag, fields: dict[str, str]) -> str:
    """Collect caption-like text from headings and labeled table fields."""
    parts: list[str] = []

    for heading in block.find_all("h2", class_="_a6-h"):
        text = heading.get_text("\n", strip=True)
        if text and text.lower() != "owner":
            parts.append(text)

    for label, value in fields.items():
        if label in CAPTION_FIELD_LABELS and value:
            parts.append(value)

    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique_parts: list[str] = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            unique_parts.append(part)

    return "\n".join(unique_parts).strip()


def _extract_location_tag(fields: dict[str, str]) -> str | None:
    for label in LOCATION_FIELD_LABELS:
        value = fields.get(label)
        if value:
            return value.strip()
    return None


def _make_post_id(
    media_ref: str | None,
    timestamp: str | None,
    source_file: str,
    index: int,
    caption_text: str,
) -> str:
    if media_ref:
        return media_ref
    digest_input = f"{source_file}:{index}:{timestamp or ''}:{caption_text[:80]}"
    return f"{source_file}#{hashlib.sha1(digest_input.encode()).hexdigest()[:12]}"


def _normalize_post_record(
    *,
    post_id: str,
    timestamp: Any,
    caption_text: str,
    location_tag: str | None,
    source: str,
    image_refs: list[str] | None = None,
) -> dict[str, Any]:
    record = {
        "post_id": post_id,
        "timestamp": timestamp,
        "caption_text": caption_text,
        "location_tag": location_tag,
        "source": source,
        "audience": None,
    }
    if image_refs:
        record["image_refs"] = image_refs
    return record


def _parse_post_blocks(html_path: Path, source: str) -> list[dict[str, Any]]:
    """
    Parse one whitelisted Instagram HTML export file into normalized post records.

    Uses defensive heuristics: each top-level block under <main> is treated as
    one post-like item. Caption, timestamp, media URI, and location are extracted
    from headings, table label/value pairs, and footer timestamps.
    """
    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main")
    if main is None:
        return []

    source_file = html_path.name
    records: list[dict[str, Any]] = []

    blocks = [child for child in main.find_all("div", recursive=False) if _is_post_block(child)]
    if not blocks:
        blocks = main.find_all("div", class_="_a6-g")

    for index, block in enumerate(blocks):
        fields = _extract_table_fields(block)
        caption_text = _extract_caption_text(block, fields)
        timestamp = _extract_timestamp(block, fields)
        location_tag = _extract_location_tag(fields)
        media_ref = _extract_media_reference(block)
        image_refs = _extract_image_references(block)
        post_id = _make_post_id(media_ref, timestamp, source_file, index, caption_text)

        if not caption_text and not location_tag and media_ref is None:
            continue

        records.append(
            _normalize_post_record(
                post_id=post_id,
                timestamp=timestamp,
                caption_text=caption_text,
                location_tag=location_tag,
                source=source,
                image_refs=image_refs,
            )
        )

    return records


def parse_html_file(html_path: Path, source: str) -> list[dict[str, Any]]:
    """Parse a single whitelisted HTML export file into normalized post records."""
    return _parse_post_blocks(html_path, source)


def parse_export(export_dir: str | Path) -> list[dict[str, Any]]:
    """
    Read an Instagram 'Download Your Information' HTML export (milestone 1).

    Maps to the base paper's data-collection step: ingest publicly scoped
    activity data only. Parsing is limited to the hardcoded whitelist in
    config.WHITELISTED_EXPORT_FILES; messages/ and inbox paths are never read.

    Normalized caption records are produced from whitelisted post-source HTML
    files (other content, profile photos, stories, and post comments). Other
    whitelisted files (personal information) are acknowledged but not parsed yet.

    Returns:
        List of dicts: {post_id, timestamp, caption_text, location_tag,
        source, audience}. audience is None until close-friends detection.
    """
    export_dir = Path(export_dir)
    if not export_dir.is_dir():
        raise FileNotFoundError(f"Export directory not found: {export_dir}")

    discovered = discover_whitelisted_files(export_dir)
    posts_path = discovered.get(POSTS_RELATIVE_PATH)
    if posts_path is None:
        raise FileNotFoundError(
            f"Required whitelisted file missing: {POSTS_RELATIVE_PATH} "
            f"under {export_dir}"
        )

    records: list[dict[str, Any]] = []
    for relative_path in POST_SOURCE_PATHS:
        resolved = discovered.get(relative_path)
        if resolved is not None:
            records.extend(
                parse_html_file(resolved, SOURCE_BY_PATH[relative_path])
            )

    return records
