"""Shift-aware weighted conformal prediction (spec §4.3, §4.4, brief §2, ADR-0002).

Invariant: calibration scores are reweighted by an estimated density ratio
``w(x) = p_test(x) / p_cal(x)`` (covariate shift, KMM) or by marginal label ratios
(label shift). The conformal threshold is the weighted quantile of the *scores*, never
of score-times-weight. Finite-sample correction uses total weight ``W`` in place of
sample count ``n``; when ``w == 1`` this reduces exactly to plain split conformal.

KMM implementation: kernel mean matching in a random-Fourier-feature approximation of
an RBF kernel, solved as ridge-regularised non-negative least squares and normalized to
mean weight 1. Approximation exists to keep the QP linear in the number of calibration
points; the kernel mean-matching objective is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from trustbioeval.conformal._quantile import weighted_quantile
from trustbioeval.conformal.split import ConformalInterval, probability_matrix
from trustbioeval.metrics._validation import validate_labels, validate_scores


def _features(matrix: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D feature array")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or Inf")
    return x


def kmm_weights(
    calibration_features: np.ndarray,
    test_features: np.ndarray,
    *,
    bandwidth: float | None = None,
    n_features: int = 256,
    regularization: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Covariate-shift weights via kernel mean matching (brief §2, arXiv:2603.26415).

    Invariant: returned weights are finite, non-negative and have mean exactly 1, so a
    uniform shift estimator leaves the split-conformal threshold unchanged.

    Parameters
    ----------
    calibration_features, test_features : ``(n, d)`` arrays with the same ``d``.
    bandwidth : RBF bandwidth ``sigma``. If ``None``, median heuristic on a pooled
        subsample of at most 1000 rows (a calibration-time choice, not a label-derived
        one).
    n_features : number of random Fourier features used to approximate the kernel.
    regularization : ridge coefficient. ``None`` uses a unit ridge penalty in kernel
        feature units (``lambda = 1``), which scales with sample and feature count
        instead of being a fixed magic number. Smaller values admit larger density
        ratios; larger values shrink toward uniform weights.
    seed : fixed seed for the Fourier features; same inputs + seed give same weights.
    """
    x_cal = _features(calibration_features, "calibration_features")
    x_test = _features(test_features, "test_features")
    if x_cal.shape[1] != x_test.shape[1]:
        raise ValueError("calibration and test feature widths differ")
    if n_features < 1:
        raise ValueError("n_features must be >= 1")
    if regularization is not None and regularization < 0.0:
        raise ValueError("regularization must be non-negative or None")

    n_cal = x_cal.shape[0]
    if bandwidth is None:
        pooled = np.vstack((x_cal, x_test))
        rng_med = np.random.default_rng(seed)
        pick = rng_med.choice(len(pooled), size=min(1000, len(pooled)), replace=False)
        sample = pooled[pick]
        if len(sample) < 2:
            raise ValueError("need at least two pooled rows for median heuristic")
        diff = sample[:, None, :] - sample[None, :, :]
        sq = np.sum(diff * diff, axis=-1)
        upper = np.triu_indices(len(sample), k=1)
        median_sq = float(np.median(sq[upper]))
        bandwidth = float(np.sqrt(median_sq))
    bandwidth = float(bandwidth)
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("RBF bandwidth must be finite and positive")

    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, 1.0 / bandwidth, size=(x_cal.shape[1], n_features))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
    phi_cal = np.sqrt(2.0 / n_features) * np.cos(x_cal @ omega + phase)
    phi_test = np.sqrt(2.0 / n_features) * np.cos(x_test @ omega + phase)

    # KMM objective: min_{w>=0} || Phi_cal^T w - (n_cal/n_test) sum_j phi(x_test_j) ||^2.
    target = (n_cal / x_test.shape[0]) * phi_test.sum(axis=0)
    lam = 1.0 if regularization is None else regularization * n_cal * n_features
    if lam > 0.0:
        a = np.vstack((phi_cal.T, np.sqrt(lam) * np.eye(n_cal)))
        b = np.concatenate((target, np.sqrt(lam) * np.ones(n_cal)))
    else:
        a, b = phi_cal.T, target
    w, _ = nnls(a, b)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("KMM produced no positive weights")
    return w / (total / n_cal)


def label_shift_weights(
    calibration_labels: np.ndarray,
    test_label_marginal: dict[int, float],
    calibration_label_marginal: dict[int, float] | None = None,
) -> np.ndarray:
    """Label-shift weights ``p_test(y_i) / p_cal(y_i)`` (brief §2, NeurIPS 2025 ws).

    Invariant: weights are finite, non-negative, mean 1, and depend only on the label
    of each calibration point. ``test_label_marginal`` must be an *estimate* supplied by
    the caller; this function never peeks at test labels.

    Parameters
    ----------
    calibration_labels : integer class labels of the calibration set.
    test_label_marginal : estimated marginal probability of each class under shift.
    calibration_label_marginal : observed calibration marginal; computed from
        ``calibration_labels`` when omitted.
    """
    y = np.asarray(calibration_labels, dtype=float)
    if y.ndim != 1 or y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("calibration_labels must be a non-empty finite 1-D array")
    y = y.astype(int)
    if not test_label_marginal:
        raise ValueError("test_label_marginal is empty")
    p_test = {int(k): float(v) for k, v in test_label_marginal.items()}
    if any(not np.isfinite(v) or v < 0.0 for v in p_test.values()):
        raise ValueError("test_label_marginal must contain finite non-negative values")
    if sum(p_test.values()) <= 0.0:
        raise ValueError("test_label_marginal sums to zero")

    if calibration_label_marginal is None:
        classes, counts = np.unique(y, return_counts=True)
        p_cal = {int(c): float(n) / len(y) for c, n in zip(classes, counts)}
    else:
        p_cal = {int(k): float(v) for k, v in calibration_label_marginal.items()}
    missing = sorted(set(y) - set(p_cal))
    if missing:
        raise ValueError(f"calibration marginal missing labels {missing}")
    if any(v <= 0.0 for v in p_cal.values()):
        raise ValueError("calibration label marginal must be positive for every observed class")
    if set(p_test) != set(p_cal):
        raise ValueError("test and calibration label marginals have different class sets")

    w = np.array([p_test[int(label)] / p_cal[int(label)] for label in y], dtype=float)
    return w / w.mean()


@dataclass(frozen=True)
class WeightedConformal:
    """Shift-aware conformal predictor holding per-calibration-point weights.

    Invariant: weights are validated once here; every method uses the same weighted
    quantile convention. No test labels enter threshold selection.
    """

    weights: np.ndarray

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be a non-empty finite non-negative 1-D array")
        if w.sum() <= 0.0:
            raise ValueError("weights sum to zero")
        object.__setattr__(self, "weights", w)

    def regression_intervals(
        self,
        calibration_scores: np.ndarray,
        test_predictions: np.ndarray,
        alpha: float,
    ) -> ConformalInterval:
        """Weighted conformal regression intervals; no test labels used."""
        scores = validate_scores(np.asarray(calibration_scores))
        preds = validate_scores(np.asarray(test_predictions))
        if len(scores) != len(self.weights):
            raise ValueError("calibration_scores length does not match weights")
        a = float(alpha)
        if not 0.0 < a < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        q = weighted_quantile(
            scores, self.weights, 1.0 - a, finite_sample_correction=True
        )
        return ConformalInterval(lower=preds - q, upper=preds + q)

    def classification_sets(
        self,
        calibration_labels: np.ndarray,
        calibration_probabilities: np.ndarray,
        test_probabilities: np.ndarray,
        labels: tuple[int, ...],
        alpha: float,
    ) -> np.ndarray:
        """Weighted conformal classification sets, shape ``(n_test, n_labels)``."""
        y = validate_labels(np.asarray(calibration_labels))
        p_cal = probability_matrix(calibration_probabilities, "calibration_probabilities")
        p_test = probability_matrix(test_probabilities, "test_probabilities")
        if len(y) != len(self.weights) or len(y) != len(p_cal):
            raise ValueError("calibration inputs and weights must have the same length")
        label_tuple = tuple(int(v) for v in labels)
        if not label_tuple or len(set(label_tuple)) != len(label_tuple):
            raise ValueError("labels must be a non-empty set of distinct class indices")
        if max(y) >= p_cal.shape[1] or min(y) < 0:
            raise ValueError("calibration labels index outside the probability columns")
        if p_test.shape[1] < p_cal.shape[1]:
            raise ValueError("test probability matrix has fewer columns than calibration")
        a = float(alpha)
        if not 0.0 < a < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        scores = 1.0 - p_cal[np.arange(len(y)), y]
        q = weighted_quantile(
            scores, self.weights, 1.0 - a, finite_sample_correction=True
        )
        return p_test[:, list(label_tuple)] >= 1.0 - q
