"""Mamdani fuzzy visibility inference (Aghasian et al., 2017, Tables 3 and 4)."""

from __future__ import annotations

import numpy as np

from digital_footprint.config import FUZZY_MF, FUZZY_RULES

_OUTPUT_POINTS = 801


def gbell(x: np.ndarray | float, a: float, b: float, c: float) -> np.ndarray:
    """Generalized bell membership: 1 / (1 + |(x - c)/a| ** (2*b)) (Table 3)."""
    x_arr = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.abs((x_arr - c) / a) ** (2.0 * b))


def _clip(value: float, var_name: str) -> float:
    low, high = FUZZY_MF[var_name]["range"]
    return float(np.clip(value, low, high))


def _memberships(value: float, var_name: str) -> dict[str, float]:
    clipped = _clip(value, var_name)
    return {
        label: float(gbell(clipped, a, b, c))
        for label, (a, b, c) in FUZZY_MF[var_name]["sets"].items()
    }


def fuzzy_visibility(
    accessibility: float,
    difficulty: float,
    reliability: float,
) -> float:
    """
    Mamdani visibility score from accessibility, difficulty, and reliability.

    Fuzzifies inputs with Table 3 generalized bell MFs, fires Table 4 rules
    with min AND / min implication / max aggregation, and defuzzifies with
    the centroid formula sum(x * mu) / sum(mu) over [0, 8].
    """
    acc = _memberships(accessibility, "accessibility")
    dif = _memberships(difficulty, "difficulty")
    rel = _memberships(reliability, "reliability")

    x = np.linspace(0.0, 8.0, _OUTPUT_POINTS)
    aggregated = np.zeros_like(x)
    vis_sets = FUZZY_MF["visibility"]["sets"]

    for acc_set, dif_set, rel_set, vis_set in FUZZY_RULES:
        antecedents: list[float] = []
        if acc_set is not None:
            antecedents.append(acc[acc_set])
        if dif_set is not None:
            antecedents.append(dif[dif_set])
        if rel_set is not None:
            antecedents.append(rel[rel_set])
        firing = min(antecedents) if antecedents else 1.0

        a, b, c = vis_sets[vis_set]
        implied = np.minimum(gbell(x, a, b, c), firing)
        aggregated = np.maximum(aggregated, implied)

    mass = float(np.sum(aggregated))
    if mass == 0.0:
        return 0.0
    return float(np.sum(x * aggregated) / mass)
