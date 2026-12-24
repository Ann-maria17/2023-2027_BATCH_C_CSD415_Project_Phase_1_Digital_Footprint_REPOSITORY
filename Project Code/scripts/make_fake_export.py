#!/usr/bin/env python3
"""Build a fictional Instagram HTML export zip for local testing.

Usage:
    python3 scripts/make_fake_export.py --profile quiet|mixed|heavy --out path/to/file.zip

All captions are invented. The only identity used is the fictional person
Alex Doe, alex.doe@example.com, and +91 90000 00000.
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


def write_fake_export(profile: str, out_zip: Path) -> Path:
    """Write a zip of the chosen profile to out_zip and return that path."""
    if profile not in PROFILE_BUILDERS:
        raise ValueError(f"Unknown profile {profile!r}; use quiet, mixed, or heavy")
    files = PROFILE_BUILDERS[profile]()
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, content in files.items():
            archive.writestr(relative, content)
    return out_zip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a fictional Instagram HTML export zip"
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=sorted(PROFILE_BUILDERS),
        help="quiet, mixed, or heavy fixture profile",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output zip path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    path = write_fake_export(args.profile, args.out)
    print(f"Wrote {args.profile} export to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())