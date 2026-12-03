"""Plain split-conformal prediction — the baseline arm only (spec §4.3, brief §2).

Invariant: coverage is finite-sample marginal-valid when calibration and test scores are
exchangeable. Under covariate shift this arm is deliberately *not* valid; it is kept so
the shift-aware arm has a fair straw-free comparison.

Regression nonconformity score: absolute residual ``|y - yhat|`` on calibration.
Classification nonconformity score: ``1 - p(y_true)`` on calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trustbioeval.conformal._quantile import weighted_quantile
from trustbioeval.metrics._validation import (
    validate_labels,
    validate_probabilities,
    validate_scores,
)


@dataclass(frozen=True)
class ConformalInterval:
    """Two-sided interval for each test point. Invariant: lower <= upper."""

    lower: np.ndarray
    upper: np.ndarray

    @property
    def half_width(self) -> np.ndarray:
        return 0.5 * (self.upper - self.lower)

    @property
    def mean_width(self) -> float:
        return float(np.mean(self.upper - self.lower))


def _check_alpha(alpha: float) -> float:
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return a


def probability_matrix(values: np.ndarray, name: str) -> np.ndarray:
    """Validate an ``(n, n_labels)`` probability matrix via the project's [0,1] contract."""
    p = np.asarray(values, dtype=float)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D probability matrix")
    validate_probabilities(p.reshape(-1))
    return p


def regression_intervals(
    calibration_scores: np.ndarray,
    test_predictions: np.ndarray,
    alpha: float,
) -> ConformalInterval:
    """Split-conformal regression intervals from absolute-residual scores.

    Invariant: with exchangeable scores, marginal coverage is at least ``1-alpha`` up
    to the standard finite-sample discretisation. No test labels are used.
    """
    scores = validate_scores(np.asarray(calibration_scores))
    preds = validate_scores(np.asarray(test_predictions))
    a = _check_alpha(alpha)
    # Unit weights + conformal correction == ceil((n+1)*(1-alpha)) order statistic.
    q = weighted_quantile(
        scores, np.ones_like(scores), 1.0 - a, finite_sample_correction=True
    )
    return ConformalInterval(lower=preds - q, upper=preds + q)


def classification_sets(
    calibration_labels: np.ndarray,
    calibration_probabilities: np.ndarray,
    test_probabilities: np.ndarray,
    labels: tuple[int, ...],
    alpha: float,
) -> np.ndarray:
    """Split-conformal classification sets, shape ``(n_test, n_labels)``, dtype bool.

    Invariant: a label enters the set iff its nonconformity ``1-p(label)`` is no larger
    than the calibrated quantile. Under exchangeability, the true label is included with
    marginal probability at least ``1-alpha`` (finite-sample discretisation aside).
    """
    y = validate_labels(np.asarray(calibration_labels))
    p_cal = probability_matrix(calibration_probabilities, "calibration_probabilities")
    p_test = probability_matrix(test_probabilities, "test_probabilities")
    a = _check_alpha(alpha)
    if len(y) != len(p_cal):
        raise ValueError("labels and calibration probabilities must have the same length")
    label_tuple = tuple(int(v) for v in labels)
    if not label_tuple or len(set(label_tuple)) != len(label_tuple):
        raise ValueError("labels must be a non-empty set of distinct class indices")
    if max(y) >= p_cal.shape[1] or min(y) < 0:
        raise ValueError("calibration labels index outside the probability columns")
    if p_test.shape[1] < p_cal.shape[1]:
        raise ValueError("test probability matrix has fewer columns than calibration")

    scores = 1.0 - p_cal[np.arange(len(y)), y]
    q = weighted_quantile(
        scores, np.ones_like(scores), 1.0 - a, finite_sample_correction=True
    )
    return p_test[:, list(label_tuple)] >= 1.0 - q
