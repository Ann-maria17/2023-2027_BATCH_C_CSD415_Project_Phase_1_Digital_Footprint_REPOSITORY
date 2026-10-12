"""Mamdani fuzzy visibility against Aghasian et al. Tables 5 and 8."""

from __future__ import annotations

import pytest

from digital_footprint.fuzzy import fuzzy_visibility

MATCHING_CASES = [
    ((4, 0, 1), 7.32, "Table 5 user a"),
    ((2.75, 2.5, 0.96), 7.32, "Table 8"),
    ((1.5, 1.5, 0.76), 4.11, "Table 8"),
    ((2.5, 2.75, 0.97), 7.3, "Table 8"),
]


@pytest.mark.parametrize(("inputs", "expected", "label"), MATCHING_CASES)
def test_fuzzy_visibility_paper_values(
    inputs: tuple[float, float, float], expected: float, label: str
) -> None:
    actual = fuzzy_visibility(*inputs)
    print(f"{label} inputs={inputs} expected={expected} actual={actual}")
    assert actual == pytest.approx(expected, abs=0.3)


@pytest.mark.xfail(
    strict=True,
    reason="reliability 0 is outside every reliability MF, degenerate input",
)
def test_table5_user_b_degenerate_reliability() -> None:
    actual = fuzzy_visibility(0, 3, 0)
    print(f"Table 5 user b inputs=(0, 3, 0) expected=0.884 actual={actual}")
    assert actual == pytest.approx(0.884, abs=0.3)


@pytest.mark.xfail(
    strict=True,
    reason='only rule 11 fires with Table 3/4 as printed, so output is "Low"',
)
def test_table5_user_c_only_rule_11() -> None:
    actual = fuzzy_visibility(2, 1.5, 0.5)
    print(f"Table 5 user c inputs=(2, 1.5, 0.5) expected=4.12 actual={actual}")
    assert actual == pytest.approx(4.12, abs=0.3)


@pytest.mark.xfail(
    strict=True,
    reason="paper value not reproducible from printed tables",
)
def test_table8_not_reproducible() -> None:
    actual = fuzzy_visibility(1.25, 1.25, 0.46)
    print(f"Table 8 inputs=(1.25, 1.25, 0.46) expected=1.5 actual={actual}")
    assert actual == pytest.approx(1.5, abs=0.3)


def test_all_public_gt_mixed_gt_all_private() -> None:
    all_public = fuzzy_visibility(4, 0, 1)
    mixed = fuzzy_visibility(2, 1.5, 0.5)
    all_private = fuzzy_visibility(0, 3, 0)
    print(
        "validation all_public="
        f"{all_public} mixed={mixed} all_private={all_private}"
    )
    assert all_public > mixed > all_private


def test_app_range_same_reliability_private_matches_public() -> None:
    private = fuzzy_visibility(2, 1.0, 0.462)
    public = fuzzy_visibility(4, 1.0, 0.462)
    print(f"app range private={private} public={public}")
    assert private == pytest.approx(public, abs=0.05)
