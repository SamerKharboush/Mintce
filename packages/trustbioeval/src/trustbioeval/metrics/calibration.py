"""Calibration metrics: Brier score and ECE (spec §4.3, bp §5.5, §11.2).

Brier and ECE tested against known calibrated and miscalibrated fixtures.

ECE convention: equal-width binning (10 bins on [0,1]), weighted by bin occupancy.
The ECE is sum_b (n_b/N) * |acc_b - conf_b| where acc_b is the fraction of positives in
bin b and conf_b is the mean predicted probability in bin b.
"""

from __future__ import annotations

import numpy as np


from ._validation import (  # noqa: E402
    validate_labels as _validate_labels,
)
from ._validation import (
    validate_probabilities as _validate_probabilities,
)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score = mean((p - y)^2).

    Invariant: invalid probabilities or missing labels raise; never silently coerced.
    """
    p = _validate_probabilities(y_prob)
    y = _validate_labels(y_true)
    if len(p) != len(y):
        raise ValueError("y_true and y_prob must have the same length")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Expected calibration error with equal-width bins.

    Invariant: invalid probabilities or missing labels raise; never silently coerced.
    Perfectly calibrated input gives ECE near zero; deliberately overconfident input gives
    a clearly larger value.
    """
    p = _validate_probabilities(y_prob)
    y = _validate_labels(y_true)
    if len(p) != len(y):
        raise ValueError("y_true and y_prob must have the same length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p, edges[1:-1], right=False)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        acc_b = float(y[mask].mean())
        conf_b = float(p[mask].mean())
        ece += (n_b / len(p)) * abs(acc_b - conf_b)
    return float(ece)