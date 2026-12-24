"""Safe, whitelist-only extraction of an uploaded Instagram export zip.

Only the files listed in config.WHITELISTED_EXPORT_FILES are ever written to
disk. Everything else in the zip (including messages/ and inbox/) is skipped
without being read. Size limits guard against zip bombs.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from digital_footprint.config import WHITELISTED_EXPORT_FILES

MAX_MEMBER_BYTES = 50 * 1024 * 1024   # per extracted file
MAX_TOTAL_BYTES = 200 * 1024 * 1024   # across all extracted files
BLOCKED_SEGMENTS = frozenset({"messages", "inbox"})
_CHUNK = 64 * 1024


def _clean(name: str) -> str:
    cleaned = name.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _safe_relative(name: str) -> str | None:
    """Return a cleaned safe relative path, or None if unsafe/blocked."""
    name = _clean(name)
    if not name or name.startswith("/"):
        return None
    parts = [part for part in name.split("/") if part]
    if not parts or ".." in parts:
        return None
    if {part.lower() for part in parts} & BLOCKED_SEGMENTS:
        return None
    return "/".join(parts)


def match_whitelisted(name: str) -> str | None:
    """Return the whitelisted relative path this zip member maps to, or None."""
    name = _safe_relative(name)
    if name is None:
        return None
    for entry in WHITELISTED_EXPORT_FILES:
        if name == entry or name.endswith("/" + entry):
            return entry
    return None


def match_extra(name: str, extra_files: tuple[str, ...] | list[str]) -> str | None:
    """Return the allowed extra relative path this zip member maps to, or None."""
    name = _safe_relative(name)
    if name is None:
        return None
    for entry in extra_files:
        if name == entry or name.endswith("/" + entry):
            return entry
    return None


def extract_whitelisted(
    zip_path: str | Path,
    dest: str | Path,
    extra_files: tuple[str, ...] | list[str] = (),
) -> list[str]:
    """
    Copy only whitelisted members of the zip into dest, under their
    whitelisted relative paths (never under the zip's own member names).

    extra_files are extra safe relative paths allowed in addition to the
    whitelist (for example, images referenced by whitelisted HTML). A missing
    or oversized extra file is skipped. Raises ValueError if a whitelisted
    member or the total is unexpectedly large, zipfile.BadZipFile if the file
    is not a zip.
    """
    dest = Path(dest)
    safe_extras = tuple(
        entry
        for entry in (_safe_relative(item) for item in extra_files)
        if entry is not None
    )
    written: list[str] = []
    total = 0

    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            entry = match_whitelisted(info.filename)
            is_extra = False
            if entry is None:
                entry = match_extra(info.filename, safe_extras)
                is_extra = entry is not None
            if entry is None or entry in written:
                continue

            if info.file_size > MAX_MEMBER_BYTES:
                if is_extra:
                    continue
                raise ValueError("The export contains an unexpectedly large file.")

            target = dest / entry
            target.parent.mkdir(parents=True, exist_ok=True)

            copied = 0
            skipped = False
            with archive.open(info) as src, open(target, "wb") as out:
                while True:
                    chunk = src.read(_CHUNK)
                    if not chunk:
                        break
                    new_size = copied + len(chunk)
                    new_total = total + len(chunk)
                    if new_size > MAX_MEMBER_BYTES or new_total > MAX_TOTAL_BYTES:
                        if is_extra:
                            skipped = True
                            break
                        # Count real bytes: the size declared in the zip can lie.
                        raise ValueError(
                            "The export contains an unexpectedly large file."
                        )
                    copied = new_size
                    total = new_total
                    out.write(chunk)
            if skipped:
                target.unlink(missing_ok=True)
                continue
            written.append(entry)

    return written