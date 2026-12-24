"""Whole-word keyword matching and phone false-positive filters."""

from __future__ import annotations

from digital_footprint.config import KEYWORD_LISTS
from digital_footprint.extraction import _match_keywords, find_phones


def _relationship(caption: str) -> list[str]:
    return _match_keywords(caption, "relationship", KEYWORD_LISTS["relationship"])


def _religious(caption: str) -> list[str]:
    return _match_keywords(caption, "religious", KEYWORD_LISTS["religious"])


def test_dating_is_not_a_substring_of_updating() -> None:
    assert "dating" not in _relationship("updating my feed")


def test_dating_matches_as_a_word() -> None:
    assert "dating" in _relationship("I'm dating someone")


def test_temple_is_not_a_substring_of_template() -> None:
    assert "temple" not in _religious("html template")


def test_wife_is_not_a_substring_of_midwife() -> None:
    assert "wife" not in _relationship("midwife")


def test_church_is_not_a_substring_of_churchill() -> None:
    assert "church" not in _religious("Churchill")


def test_church_matches_as_a_word() -> None:
    assert "church" in _religious("went to church")


def test_singles_night_does_not_match_single() -> None:
    assert _relationship("singles night") == []


def test_im_single_matches() -> None:
    matches = _relationship("I'm single")
    assert "i'm single" in matches or "im single" in matches


def test_find_phones_accepts_valid_numbers() -> None:
    assert find_phones("+91 98765 43210") == ["+91 98765 43210"]
    assert find_phones("9876543210") == ["9876543210"]
    assert find_phones("call 555-123-4567") == ["555-123-4567"]


def test_find_phones_rejects_dates_times_and_short_numbers() -> None:
    assert find_phones("2024-10-05") == []
    assert find_phones("12/10/2023") == []
    assert find_phones("1234567") == []
    assert find_phones("posted at 14:30 on 2024 10 05") == []


def test_find_phones_skips_email_and_keeps_the_number() -> None:
    assert find_phones("me@x.com 9876543210") == ["9876543210"]


def test_find_addresses() -> None:
    from digital_footprint.extraction import find_addresses

    assert find_addresses('come over to 14 Temple Road on saturday') == ['14 Temple Road']
    assert find_addresses('party at my place, 23 Rose Villa, TC Road 🎉') == ['23 Rose Villa, TC Road']
    assert find_addresses("we're the second house on Church Lane") == ['Church Lane']
    assert find_addresses('i live in Sreelakshmi Nagar, drop by') == ['Sreelakshmi Nagar']
    assert find_addresses('new flat! 7b lake view road') == ['7b lake view road']
    assert find_addresses('our house on Mill Junction is finally painted') == ['Mill Junction']
    assert find_addresses('shopping on MG Road all evening') == []
    assert find_addresses('3 hour drive and still smiling') == []
    assert find_addresses('5 km road run done') == []
    assert find_addresses('Church Street is so pretty at night') == []
    assert find_addresses('we are stuck in traffic again') == []
    assert find_addresses('my home screen needs a new view') == []