"""Single-scalar temperature scaling for classification probabilities (spec §4.3).

Invariant: fitted only on a held-out calibration set, never on train or test. The
temperature minimises calibration-set NLL. It is a strictly monotone transform of the
input probabilities, so it cannot change ranking (AUROC), only confidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from trustbioeval.metrics._validation import validate_labels, validate_probabilities

_EPS = 1e-12
_T_MIN, _T_MAX = 0.05, 50.0


@dataclass(frozen=True)
class TemperatureScale:
    """Fitted scalar temperature. Invariant: T is finite and positive."""

    temperature: float

    def __call__(self, probabilities: np.ndarray) -> np.ndarray:
        """Apply the fitted temperature to probabilities; shape and ranking preserved."""
        p = validate_probabilities(np.asarray(probabilities))
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        clipped = np.clip(p, _EPS, 1.0 - _EPS)
        logits = np.log(clipped / (1.0 - clipped)) / self.temperature
        return expit(logits)


def fit_temperature(
    calibration_probabilities: np.ndarray,
    calibration_labels: np.ndarray,
) -> TemperatureScale:
    """Fit ``T`` by minimising NLL on the calibration set only.

    Invariant: no training or test labels are accepted by this function. The objective
    is the binary cross-entropy of ``sigmoid(logit(p) / T)``; the search is bounded to
    avoid degenerate ``T -> 0`` solutions from finite-precision clipping.
    """
    p = validate_probabilities(np.asarray(calibration_probabilities))
    y = validate_labels(np.asarray(calibration_labels))
    if len(p) != len(y):
        raise ValueError("probabilities and labels must have the same length")
    if len(p) < 2:
        raise ValueError("temperature needs at least two calibration observations")
    clipped = np.clip(p, _EPS, 1.0 - _EPS)
    logits = np.log(clipped / (1.0 - clipped))

    def nll(temperature: float) -> float:
        z = logits / temperature
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    result = minimize_scalar(nll, bounds=(_T_MIN, _T_MAX), method="bounded")
    if not result.success or not np.isfinite(result.x):
        raise ValueError(f"temperature fit failed: {result.message}")
    return TemperatureScale(float(result.x))
