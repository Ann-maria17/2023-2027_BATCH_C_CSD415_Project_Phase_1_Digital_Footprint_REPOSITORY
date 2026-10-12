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


def match_whitelisted(name: str) -> str | None:
    """Return the whitelisted relative path this zip member maps to, or None."""
    name = _clean(name)
    if not name or name.startswith("/"):
        return None
    parts = [part for part in name.split("/") if part]
    if ".." in parts:
        return None
    if {part.lower() for part in parts} & BLOCKED_SEGMENTS:
        return None
    for entry in WHITELISTED_EXPORT_FILES:
        if name == entry or name.endswith("/" + entry):
            return entry
    return None


def extract_whitelisted(zip_path: str | Path, dest: str | Path) -> list[str]:
    """
    Copy only whitelisted members of the zip into dest, under their
    whitelisted relative paths (never under the zip's own member names).

    Raises ValueError if a member or the total is unexpectedly large,
    zipfile.BadZipFile if the file is not a zip.
    """
    dest = Path(dest)
    written: list[str] = []
    total = 0

    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            entry = match_whitelisted(info.filename)
            if entry is None or entry in written:
                continue

            if info.file_size > MAX_MEMBER_BYTES:
                raise ValueError("The export contains an unexpectedly large file.")

            target = dest / entry
            target.parent.mkdir(parents=True, exist_ok=True)

            copied = 0
            with archive.open(info) as src, open(target, "wb") as out:
                while True:
                    chunk = src.read(_CHUNK)
                    if not chunk:
                        break
                    copied += len(chunk)
                    total += len(chunk)
                    # Count real bytes: the size declared in the zip can lie.
                    if copied > MAX_MEMBER_BYTES or total > MAX_TOTAL_BYTES:
                        raise ValueError(
                            "The export contains an unexpectedly large file."
                        )
                    out.write(chunk)
            written.append(entry)

    return written