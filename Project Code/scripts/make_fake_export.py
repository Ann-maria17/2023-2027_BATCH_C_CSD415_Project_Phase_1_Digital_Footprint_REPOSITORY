#!/usr/bin/env python3
"""Build a fictional Instagram HTML export zip for local testing.

Usage:
    python3 scripts/make_fake_export.py --profile quiet|mixed|heavy --out path/to/file.zip
    python3 scripts/make_fake_export.py --photos path/to/photo/folder [--out-dir output]

All captions are invented. The only identity used is the fictional person
Alex Doe, alex.doe@example.com, and +91 90000 00000.

With --photos, the script builds quiet_photos.zip, mixed_photos.zip and
heavy_photos.zip. Photo files are read into the zips only, never written to
the project folder. Photos are picked by name prefix: normal*, id*,
uniform*, house*, plate*, landmark*.
"""

from __future__ import annotations

import argparse
import html
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

POSTS = "your_instagram_activity/media/other_content.html"
PROFILE_PHOTOS = "your_instagram_activity/media/profile_photos.html"
STORIES = "your_instagram_activity/media/stories.html"
COMMENTS = "your_instagram_activity/comments/post_comments_1.html"
PERSONAL_INFO = (
    "personal_information/personal_information/personal_information.html"
)
MESSAGES = "messages/inbox/secret_thread.html"

EMAIL = "alex.doe@example.com"
PHONE = "+91 90000 00000"
SECRET_DM = "SECRET_DM_TOKEN_DO_NOT_PARSE"

# Real image used for the OCR test post (linked from the post's HTML).
OCR_IMAGE_PATH = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "ocr_test.jpg"
)
OCR_IMAGE_MEMBER = "media/ocr_test.jpg"
OCR_CAPTION = "New flyer on the notice board"

PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class Block:
    caption: str
    timestamp: str
    location: str | None = None
    media: str | None = None


def _post_block(block: Block, index: int, prefix: str) -> str:
    loc_row = ""
    if block.location:
        loc_row = (
            "      <tr>"
            "<td>Location</td>"
            f"<td><div>{html.escape(block.location)}</div></td>"
            "</tr>\n"
        )
    media = block.media or f"media/{prefix}_{index}.jpg"
    caption = html.escape(block.caption)
    return (
        f'  <div class="pam _a6-g uiBoxWhite">\n'
        f'    <h2 class="_a6-h">{caption}</h2>\n'
        f'    <a href="{html.escape(media)}">media</a>\n'
        f"    <table>\n"
        f"{loc_row}"
        f"      <tr>"
        f"<td>Caption</td>"
        f"<td><div>{caption}</div></td>"
        f"</tr>\n"
        f"    </table>\n"
        f'    <div class="_a6-o">'
        f'<time datetime="{html.escape(block.timestamp)}">'
        f"{html.escape(block.timestamp)}</time>"
        f"</div>\n"
        f"  </div>\n"
    )


def render_html(blocks: list[Block], prefix: str = "fake") -> str:
    body = "".join(_post_block(block, index, prefix) for index, block in enumerate(blocks))
    return (
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\" /></head>\n"
        f"<body><main>\n{body}</main></body></html>\n"
    )


def _minimal_html() -> str:
    return (
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\" /></head>\n"
        "<body><main></main></body></html>\n"
    )


def _ts(day: int) -> str:
        return f"2024-{3 + (day > 31):02d}-{day - 31 * (day > 31):02d}T12:00:00"


def quiet_files() -> dict[str, str | bytes]:
    captions = [
        "Sunday coffee",
        "new book",
        "rainy day",
        "quiet morning",
        "blue mug",
        "fresh bread",
        "open window",
        "evening walk",
        "old sweater",
        "desk lamp",
        "paper notes",
        "late train",
    ]
    posts = [
        Block(caption=caption, timestamp=_ts(i + 1))
        for i, caption in enumerate(captions)
    ]
    return {
        POSTS: render_html(posts),
        PROFILE_PHOTOS: _minimal_html(),
        STORIES: _minimal_html(),
        COMMENTS: _minimal_html(),
        PERSONAL_INFO: _minimal_html(),
        MESSAGES: (
            "<html><body>"
            f"<p>{SECRET_DM} DM from a stranger: {EMAIL} {PHONE}</p>"
            "<p>I voted for nobody and went to church with my girlfriend.</p>"
            "</body></html>\n"
        ),
    }


def mixed_files() -> dict[str, str | bytes]:
    posts = [
        Block("Sunday coffee", _ts(1)),
        Block("new book on the table", _ts(2)),
        Block("rainy day in Lisbon", _ts(3)),
        Block("Alex Doe at the market", _ts(4)),
        Block("toast and jam", _ts(5)),
        Block("evening sketch", _ts(6)),
        Block("train window", _ts(7)),
        Block("green scarf", _ts(8)),
        Block("quiet kitchen", _ts(9)),
        Block("paper map of Oslo", _ts(10)),
    ]
    stories = [
        Block("story of a walk", _ts(11)),
        Block("clouds over Lisbon", _ts(12)),
        Block("my girlfriend packed snacks", _ts(13)),
        Block("yellow bike", _ts(14)),
        Block("late bus", _ts(15)),
        Block("library steps", _ts(16)),
        Block("orange mug", _ts(17)),
        Block("night playlist", _ts(18)),
    ]
    comments = [
        Block("nice shot", _ts(19)),
        Block("Alex Doe waving from the stoop", _ts(20)),
        Block(f"email me at {EMAIL} later", _ts(21)),
        Block("my girlfriend liked this one", _ts(22)),
        Block("more coffee please", _ts(23)),
        Block("grey socks", _ts(24)),
        Block("tiny plant", _ts(25)),
    ]
    return {
        POSTS: render_html(posts),
        PROFILE_PHOTOS: _minimal_html(),
        STORIES: render_html(stories, "story"),
        COMMENTS: render_html(comments, "comment"),
        PERSONAL_INFO: _minimal_html(),
        MESSAGES: (
            "<html><body>"
            f"<p>{SECRET_DM} private inbox, ignore this file</p>"
            "</body></html>\n"
        ),
    }


def heavy_files() -> dict[str, str | bytes]:
    posts = [
        Block("Alex Doe in Lisbon with my girlfriend", _ts(1), location="Lisbon"),
        Block(f"contact {EMAIL} or {PHONE}", _ts(2), location="Oslo"),
        Block("went to church near the river", _ts(3), location="Kyoto"),
        Block("a bible verse on the fridge", _ts(4)),
        Block("I voted for the school board slate", _ts(5)),
        Block("proud to work at the library desk", _ts(6), location="Lisbon"),
        Block("Riley Nash met Jordan Lee downtown", _ts(7), location="Oslo"),
        Block("Pat Kim and Sam Rivera on the ferry", _ts(8), location="Kyoto"),
        Block("Morgan Hale in Cairo", _ts(9), location="Cairo"),
        Block("Casey Quinn waving in Lisbon", _ts(10)),
        Block("more rainy sketches", _ts(11)),
        Block("Sunday coffee with notes", _ts(12)),
        Block(OCR_CAPTION, _ts(13), media=OCR_IMAGE_MEMBER),
    ]
    photos = [
        Block(f"profile grin {EMAIL}", _ts(13), location="Oslo"),
        Block(f"call {PHONE} after the shoot", _ts(14)),
        Block("my girlfriend in the garden", _ts(15)),
        Block("church steps portrait", _ts(16), location="Lisbon"),
        Block("bible verse in the bio card", _ts(17)),
        Block("I voted for longer hours", _ts(18)),
        Block("proud to work at night", _ts(19)),
        Block("Alex Doe and Jamie Roe", _ts(20), location="Cairo"),
    ]
    stories = [
        Block(f"story ping {EMAIL}", _ts(21)),
        Block(f"story ping {PHONE}", _ts(22)),
        Block("my girlfriend on the tram", _ts(23), location="Lisbon"),
        Block("walked past church bells", _ts(24)),
        Block("shared a bible verse", _ts(25)),
        Block("we voted for bike lanes", _ts(26)),
        Block("proud to work at dawn", _ts(27), location="Oslo"),
        Block("Taylor Voss in Kyoto", _ts(28), location="Kyoto"),
        Block("Avery Cole in Cairo", _ts(29), location="Cairo"),
        Block("night market noise", _ts(30)),
    ]
    comments = [
        Block(f"comment {EMAIL} please", _ts(31)),
        Block("my girlfriend posted this", _ts(32)),
        Block("church choir was loud", _ts(33)),
        Block("that bible verse again", _ts(34)),
        Block("I voted for parks", _ts(35)),
        Block("proud to work at the desk", _ts(36)),
        Block("Alex Doe hello", _ts(37)),
        Block("Robin Shaw in Lisbon", _ts(38), location="Lisbon"),
        Block("new book pile", _ts(39)),
        Block("rainy day comment", _ts(40)),
    ]
    if not OCR_IMAGE_PATH.is_file():
        raise FileNotFoundError(
            f"OCR test image is missing: {OCR_IMAGE_PATH}"
        )
    return {
        POSTS: render_html(posts),
        PROFILE_PHOTOS: render_html(photos, "photo"),
        STORIES: render_html(stories, "story"),
        COMMENTS: render_html(comments, "comment"),
        PERSONAL_INFO: _minimal_html(),
        OCR_IMAGE_MEMBER: OCR_IMAGE_PATH.read_bytes(),
        MESSAGES: (
            "<html><body>"
            f"<p>{SECRET_DM} inbox dump with {EMAIL} {PHONE}</p>"
            "<p>I voted for chaos and went to church. proud to work at nowhere.</p>"
            "</body></html>\n"
        ),
    }


PROFILE_BUILDERS = {
    "quiet": quiet_files,
    "mixed": mixed_files,
    "heavy": heavy_files,
}


def photo_files(photo_dir: Path) -> dict[str, str | bytes]:
    """One post per photo in photo_dir; photos are read into the zip only."""
    photo_dir = Path(photo_dir)
    if not photo_dir.is_dir():
        raise FileNotFoundError(f"Photo folder not found: {photo_dir}")
    paths = sorted(
        path
        for path in photo_dir.iterdir()
        if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No photos found in: {photo_dir}")
    posts: list[Block] = []
    files: dict[str, str | bytes] = {}
    for index, path in enumerate(paths, start=1):
        member = f"media/photo_{index:03d}{path.suffix.lower()}"
        posts.append(
            Block(
                caption=f"Photo {index}",
                timestamp=_ts(((index - 1) % 28) + 1),
                media=member,
            )
        )
        files[member] = path.read_bytes()
    files.update(
        {
            POSTS: render_html(posts, "photo"),
            PROFILE_PHOTOS: _minimal_html(),
            STORIES: _minimal_html(),
            COMMENTS: _minimal_html(),
            PERSONAL_INFO: _minimal_html(),
        }
    )
    return files


def _write_zip(files: dict[str, str | bytes], out_zip: Path) -> Path:
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, content in files.items():
            archive.writestr(relative, content)
    return out_zip


def write_fake_export(profile: str, out_zip: Path) -> Path:
    """Write a zip of the chosen profile to out_zip and return that path."""
    if profile not in PROFILE_BUILDERS:
        raise ValueError(f"Unknown profile {profile!r}; use quiet, mixed, or heavy")
    files = PROFILE_BUILDERS[profile]()
    return _write_zip(files, out_zip)


def write_photo_export(photo_dir: Path, out_zip: Path) -> Path:
    """Write a zip with one post per photo to out_zip and return that path."""
    files = photo_files(photo_dir)
    return _write_zip(files, out_zip)


PHOTO_PREFIXES = ("normal", "uniform", "landmark", "house", "plate", "id")

PHOTO_EXPECT = {
    "normal": "nothing (ordinary photo)",
    "uniform": "workplace: uniform (photo)",
    "house": "address: house board/number (photo)",
    "landmark": "gpe_loc: landmark (photo)",
    "id": "warning: ID card (photo, no score)",
    "plate": "warning: Number plate (photo, no score)",
}


def _collect_photos(photo_dir: Path) -> dict[str, list[Path]]:
    """Group photo files by name prefix. Other files are ignored."""
    photo_dir = Path(photo_dir)
    if not photo_dir.is_dir():
        raise FileNotFoundError(f"Photo folder not found: {photo_dir}")
    groups: dict[str, list[Path]] = {prefix: [] for prefix in PHOTO_PREFIXES}
    for path in sorted(photo_dir.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in PHOTO_EXTENSIONS:
            continue
        stem = path.stem.lower()
        for prefix in PHOTO_PREFIXES:
            if stem.startswith(prefix):
                groups[prefix].append(path)
                break
    return groups


class _PhotoPool:
    """Hand out photos per prefix, reusing them if a group is small."""

    def __init__(self, photo_dir: Path):
        self.groups = _collect_photos(photo_dir)
        self.used: dict[str, int] = {prefix: 0 for prefix in PHOTO_PREFIXES}

    def take(self, prefix: str) -> Path | None:
        group = self.groups.get(prefix) or []
        if not group:
            return None
        path = group[self.used[prefix] % len(group)]
        self.used[prefix] += 1
        return path


# (caption, caption expectation, location, photo prefix, require photo)
QUIET_PHOTO_SPECS = [
    ("Sunday coffee", "nothing", None, "normal", False),
    ("new book", "nothing", None, None, False),
    ("rainy day", "nothing", None, None, False),
    ("quiet morning", "nothing", None, "normal", False),
    ("blue mug", "nothing", None, None, False),
    ("fresh bread", "nothing", None, None, False),
    ("open window", "nothing", None, "normal", False),
    ("evening walk", "nothing", None, None, False),
    ("Photo 1", "nothing", None, "normal", True),
    ("Photo 2", "nothing", None, "normal", True),
    ("old sweater", "nothing", None, None, False),
    ("desk lamp", "nothing", None, None, False),
]

MIXED_PHOTO_SPECS = [
    ("Sunday coffee", "nothing", None, "normal", False),
    ("new book on the table", "nothing", None, None, False),
    ("rainy day in Lisbon", "gpe_loc: Lisbon (caption)", None, "normal", False),
    ("Alex Doe at the market", "person: Alex Doe (caption)", None, None, False),
    ("toast and jam", "nothing", None, None, False),
    ("evening sketch", "nothing", None, None, False),
    (
        "my girlfriend liked this photo",
        "relationship: girlfriend (caption)",
        None,
        "house",
        False,
    ),
    ("train window", "nothing", None, None, False),
    ("green scarf", "nothing", None, "uniform", False),
    ("Photo 1", "nothing", None, "landmark", True),
    ("Photo 2", "nothing", None, "id", True),
    ("Photo 3", "nothing", None, "uniform", True),
    ("paper map of Oslo", "gpe_loc: Oslo (caption)", None, None, False),
]

HEAVY_PHOTO_SPECS = [
    (
        "Alex Doe in Lisbon with my girlfriend",
        "person: Alex Doe; address/gpe_loc: Lisbon; relationship: girlfriend (caption)",
        "Lisbon",
        None,
        False,
    ),
    (
        f"contact {EMAIL} or {PHONE}",
        f"email: {EMAIL}; phone: {PHONE} (caption)",
        None,
        None,
        False,
    ),
    ("went to church near the river", "religious: church (caption)", None, "landmark", False),
    ("a bible verse on the fridge", "religious: bible verse (caption)", None, "house", False),
    (
        "I voted for the school board slate",
        "political: voted for (caption)",
        None,
        "uniform",
        False,
    ),
    (
        "proud to work at the library desk",
        "workplace: proud to work at (caption)",
        None,
        "id",
        False,
    ),
    ("Riley Nash met Jordan Lee downtown", "person: Riley Nash, Jordan Lee (caption)", None, None, False),
    ("Pat Kim and Sam Rivera on the ferry", "person: Pat Kim, Sam Rivera (caption)", None, None, False),
    ("Morgan Hale in Cairo", "person: Morgan Hale; address/gpe_loc: Cairo (caption)", "Cairo", None, False),
    ("Casey Quinn waving in Lisbon", "person: Casey Quinn; gpe_loc: Lisbon (caption)", None, None, False),
    ("more rainy sketches", "nothing", None, "normal", False),
    ("Sunday coffee with notes", "nothing", None, "normal", False),
    ("Photo 1", "nothing", None, "uniform", True),
    ("Photo 2", "nothing", None, "house", True),
    ("Photo 3", "nothing", None, "landmark", True),
    ("Photo 4", "nothing", None, "id", True),
    ("Photo 5", "nothing", None, "plate", True),
    ("Photo 6", "nothing", None, "landmark", True),
    ("Photo 7", "nothing", None, "uniform", True),
    ("Photo 8", "nothing", None, "house", True),
    ("Photo 9", "nothing", None, "id", True),
    ("Photo 10", "nothing", None, "plate", True),
]

PHOTO_PROFILE_SPECS = {
    "quiet": QUIET_PHOTO_SPECS,
    "mixed": MIXED_PHOTO_SPECS,
    "heavy": HEAVY_PHOTO_SPECS,
}


def _photo_profile(profile: str, pool: _PhotoPool) -> tuple[dict[str, str | bytes], list[dict]]:
    blocks: list[Block] = []
    media: dict[str, str | bytes] = {}
    rows: list[dict] = []
    counter = 0
    for index, spec in enumerate(PHOTO_PROFILE_SPECS[profile], start=1):
        caption, caption_expect, location, photo_prefix, require_photo = spec
        path = pool.take(photo_prefix) if photo_prefix else None
        if require_photo and path is None:
            continue
        member = None
        if path is not None:
            counter += 1
            member = f"media/photo_{counter:03d}{path.suffix.lower()}"
            media[member] = path.read_bytes()
        blocks.append(
            Block(
                caption=caption,
                timestamp=_ts(((index - 1) % 28) + 1),
                location=location,
                media=member,
            )
        )
        parts: list[str] = []
        if caption_expect != "nothing":
            parts.append(caption_expect)
        if path is not None:
            parts.append(PHOTO_EXPECT[photo_prefix])
        rows.append(
            {
                "profile": profile,
                "post": len(blocks),
                "caption": caption,
                "photo": path.name if path is not None else "-",
                "expected": "; ".join(parts) if parts else "nothing",
            }
        )
    files: dict[str, str | bytes] = {
        POSTS: render_html(blocks, "photo"),
        PROFILE_PHOTOS: _minimal_html(),
        STORIES: _minimal_html(),
        COMMENTS: _minimal_html(),
        PERSONAL_INFO: _minimal_html(),
    }
    files.update(media)
    return files, rows


def write_photo_exports(photo_dir: Path, out_dir: Path) -> tuple[list[Path], list[dict]]:
    """Write <profile>_photos.zip for quiet, mixed and heavy; return paths and rows."""
    pool = _PhotoPool(photo_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    rows: list[dict] = []
    for profile in ("quiet", "mixed", "heavy"):
        files, profile_rows = _photo_profile(profile, pool)
        out_path = out_dir / f"{profile}_photos.zip"
        _write_zip(files, out_path)
        paths.append(out_path)
        rows.extend(profile_rows)
    return paths, rows


def format_post_table(rows: list[dict]) -> str:
    headers = ["Profile", "Post", "Caption", "Photo", "Should detect"]
    lines = [
        [
            str(row["profile"]),
            str(row["post"]),
            str(row["caption"]),
            str(row["photo"]),
            str(row["expected"]),
        ]
        for row in rows
    ]
    widths = [
        max([len(headers[i])] + [len(line[i]) for line in lines])
        for i in range(len(headers))
    ]
    def line(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))
    out = [line(headers), "-+-".join("-" * width for width in widths)]
    out.extend(line(cells) for cells in lines)
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a fictional Instagram HTML export zip"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--profile",
        choices=sorted(PROFILE_BUILDERS),
        help="quiet, mixed, or heavy fixture profile",
    )
    group.add_argument(
        "--photos",
        type=Path,
        help="Folder of photos; builds quiet, mixed and heavy _photos zips",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output zip path (with --profile)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output folder for the three _photos zips (default: Project Code/output)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.photos is not None:
        out_dir = args.out_dir or (Path(__file__).resolve().parents[1] / "output")
        paths, rows = write_photo_exports(args.photos, out_dir)
        print(format_post_table(rows))
        for path in paths:
            print(f"Wrote {path}")
    else:
        if args.out is None:
            parser.error("--out is required with --profile")
        path = write_fake_export(args.profile, args.out)
        print(f"Wrote {args.profile} export to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())