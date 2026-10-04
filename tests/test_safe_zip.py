import zipfile
from pathlib import Path

import pytest

from digital_footprint import safe_zip
from digital_footprint.safe_zip import extract_whitelisted, match_whitelisted

POSTS = "your_instagram_activity/media/other_content.html"


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def all_files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_only_whitelisted_files_are_written(tmp_path):
    z = make_zip(tmp_path / "a.zip", {
        POSTS: b"<main></main>",
        "messages/inbox/thread.html": b"secret",
        "../evil.html": b"x",
        "/abs.html": b"x",
        "other/readme.txt": b"x",
    })
    dest = tmp_path / "out"
    written = extract_whitelisted(z, dest)
    assert written == [POSTS]
    assert all_files(dest) == {POSTS}
    assert not (tmp_path / "evil.html").exists()


def test_nested_top_level_folder_is_found(tmp_path):
    z = make_zip(tmp_path / "a.zip", {"export/" + POSTS: b"<main></main>"})
    dest = tmp_path / "out"
    assert extract_whitelisted(z, dest) == [POSTS]
    assert all_files(dest) == {POSTS}


def test_backslash_names_and_case_insensitive_block(tmp_path):
    z = make_zip(tmp_path / "a.zip", {
        "your_instagram_activity\\media\\other_content.html": b"ok",
        "your_instagram_activity/Messages/other_content.html": b"no",
        "Inbox/your_instagram_activity/media/stories.html": b"no",
    })
    dest = tmp_path / "out"
    assert extract_whitelisted(z, dest) == [POSTS]


def test_oversized_member_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(safe_zip, "MAX_MEMBER_BYTES", 10)
    z = make_zip(tmp_path / "a.zip", {POSTS: b"x" * 100})
    with pytest.raises(ValueError):
        extract_whitelisted(z, tmp_path / "out")


def test_total_size_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(safe_zip, "MAX_TOTAL_BYTES", 15)
    z = make_zip(tmp_path / "a.zip", {
        POSTS: b"x" * 10,
        "your_instagram_activity/media/stories.html": b"y" * 10,
    })
    with pytest.raises(ValueError):
        extract_whitelisted(z, tmp_path / "out")


def test_not_a_zip(tmp_path):
    bad = tmp_path / "x.zip"
    bad.write_bytes(b"this is not a zip")
    with pytest.raises(zipfile.BadZipFile):
        extract_whitelisted(bad, tmp_path / "out")


def test_match_rejects_traversal():
    assert match_whitelisted("../" + POSTS) is None
    assert match_whitelisted("a/../" + POSTS) is None
    assert match_whitelisted("/" + POSTS) is None