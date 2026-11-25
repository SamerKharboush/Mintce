"""Shared input validation for the metric suite (ticket 06: explicit handling).

Three distinct contracts, deliberately not collapsed into one:

``validate_labels``
    Binary labels. Missing (NaN) labels are an error, never silently cast. Casting a NaN
    label with ``np.asarray(y, dtype=int)`` yields an arbitrary integer and a confusing
    downstream failure, so finiteness is checked *before* the cast.

``validate_scores``
    Real-valued decision scores for rank-based metrics (AUROC, AUPRC). Any monotonic
    score is valid input -- a logit, a decision function, a distance. Range is NOT
    constrained, because ROC and PR curves depend only on the ordering. Only finiteness
    is required, since NaN has no defined rank.

``validate_probabilities``
    Calibrated probabilities for calibration metrics (Brier, ECE). These DO require
    [0, 1]: the metrics compare a probability against an outcome frequency, so a logit
    passed here is a real bug worth catching loudly.

Keeping the score and probability contracts separate is the point. Applying the [0, 1]
rule to AUROC would reject scientifically valid model output.
"""

from __future__ import annotations

import numpy as np


def validate_labels(y: np.ndarray, *, binary: bool = True) -> np.ndarray:
    """Return labels as int, raising if any are missing or non-binary.

    Invariant: finiteness is checked before the integer cast, so a NaN label raises a
    clear error instead of becoming a garbage integer.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("Labels must be a 1-D array")
    if y.size == 0:
        raise ValueError("Labels are empty")
    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Labels contain NaN or Inf - missing labels are not allowed. "
            "Drop or impute them explicitly upstream; this function will not guess."
        )
    if binary and not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must be binary (0 or 1)")
    return y.astype(int)


def validate_scores(s: np.ndarray) -> np.ndarray:
    """Return real-valued scores as float, raising only on non-finite values.

    Invariant: the range is deliberately unconstrained. AUROC and AUPRC are rank-based,
    so logits and raw decision values are valid; only NaN/Inf are rejected because they
    have no defined rank.
    """
    s = np.asarray(s, dtype=float)
    if s.ndim != 1:
        raise ValueError("Scores must be a 1-D array")
    if not np.all(np.isfinite(s)):
        raise ValueError(
            "Scores contain NaN or Inf - refusing to silently coerce. "
            "A non-finite score has no defined rank."
        )
    return s


def validate_probabilities(p: np.ndarray) -> np.ndarray:
    """Return probabilities as float, raising if non-finite or outside [0, 1].

    Invariant: unlike :func:`validate_scores`, the range IS enforced. Calibration
    metrics compare a probability against an observed frequency, so out-of-range input
    is a bug (typically logits passed instead of probabilities).
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError("Probabilities must be a 1-D array")
    if not np.all(np.isfinite(p)):
        raise ValueError("Probabilities contain NaN or Inf - refusing to silently coerce")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError(
            "Probabilities outside [0, 1] - refusing to silently coerce. "
            "Check for logits passed instead of probabilities."
        )
    return p


def validate_same_length(*arrays: np.ndarray) -> None:
    """Raise if the given arrays differ in length."""
    lengths = {len(np.asarray(a)) for a in arrays}
    if len(lengths) > 1:
        raise ValueError(f"Inputs must have the same length; got {sorted(lengths)}")
