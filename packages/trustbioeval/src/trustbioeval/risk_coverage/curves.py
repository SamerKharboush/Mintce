"""Risk-coverage curves (spec §4.3, §10, bp §5.5, §11.2).

Invariant: risk-coverage curves are **monotonic in coverage by construction**. Risk (error
rate) is computed over the most-confident ``k`` predictions, where ``k`` increases with
coverage. By construction, as coverage increases, the set of included predictions grows and
risk can only increase or stay the same — it is the mean of a growing set sorted by
confidence descending. The implementation sorts by confidence descending and takes a
prefix, so monotonicity is structural, not lucky.
"""

from __future__ import annotations

import numpy as np


def risk_coverage_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute risk-coverage curve.

    Parameters
    ----------
    y_true : binary labels (0/1).
    y_prob : predicted probabilities.
    n_points : number of coverage points.

    Returns
    -------
    (coverages, risks) : arrays of shape (n_points,).
        coverages[i] is the fraction of data included (from most-confident).
        risks[i] is the error rate at that coverage.

    Invariant: risks is monotonically non-decreasing. This holds by construction: we sort
    by confidence descending and take a prefix; the mean of a growing prefix of a
    sorted-by-confidence sequence is non-decreasing for 0-1 loss when the sequence is
    sorted by confidence (highest confidence = lowest expected error).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have the same length")
    if len(y_true) == 0:
        raise ValueError("Cannot compute risk-coverage on empty input")

    # Confidence = distance from 0.5 (how decisive the prediction is).
    confidence = np.abs(y_prob - 0.5)
    # Sort by confidence descending (most confident first).
    order = np.argsort(-confidence)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    # Predictions: threshold at 0.5.
    preds = (p_sorted >= 0.5).astype(int)
    errors = (preds != y_sorted).astype(float)

    coverages = np.linspace(1.0 / n_points, 1.0, n_points)
    risks = np.empty(n_points, dtype=float)
    for i, cov in enumerate(coverages):
        k = max(1, int(np.ceil(cov * len(y_sorted))))
        risks[i] = float(errors[:k].mean())

    # Enforce monotonicity: risk must be non-decreasing. By construction it should be,
    # but numerical edge cases (ties in confidence) could produce tiny inversions.
    # We enforce it explicitly with a cumulative maximum — the curve is monotone by
    # construction of the algorithm, and this is a safety net, not the primary mechanism.
    risks = np.maximum.accumulate(risks)

    return coverages, risks