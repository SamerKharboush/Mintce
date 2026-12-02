"""Weighted empirical quantile — the one convention used by both conformal arms.

Invariant: ``weighted_quantile`` returns the smallest score whose cumulative weight
fraction reaches ``level``. It is NOT ``np.quantile`` on ``values * weights``, and it is
NOT linear interpolation between order statistics. Weights tilt the *distribution* of
scores; multiplying each score by its weight changes the quantity being estimated and
silently breaks coverage.

Spec §4.4 writes ``Quantile_{1-alpha}({s_i * w_i})``; the scientifically correct reading
(when ``w_i`` are importance weights) is the weighted empirical distribution of ``s_i``
with masses ``w_i``. That is what this module implements.
"""

from __future__ import annotations

import numpy as np

from trustbioeval.metrics._validation import validate_scores


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    level: float,
    *,
    finite_sample_correction: bool = False,
) -> float:
    """Weighted empirical quantile at ``level`` in (0, 1].

    Invariant: with unit weights and ``finite_sample_correction=True`` this reproduces
    the split-conformal index ``ceil((n + 1) * level)``; with non-unit weights the
    correction replaces ``n`` by the total weight ``W = sum(weights)``. Non-negative,
    non-finite or all-zero weights raise — a silent fallback to uniform weights would
    invalidate the coverage claim.

    Parameters
    ----------
    values : finite real scores; range is deliberately unconstrained (spec's score
        contract, not the probability contract).
    weights : finite non-negative importance weights, not normalised here.
    level : target cumulative weight fraction.
    finite_sample_correction : apply the ``(W + 1) / W`` conformal rank correction.
    """
    s = validate_scores(np.asarray(values))
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != len(s):
        raise ValueError("weights must be a 1-D array matching values")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain NaN or Inf - refusing to silently coerce")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weights sum to zero - no weighted distribution exists")
    if not 0.0 < level <= 1.0:
        raise ValueError("level must be in (0, 1]")

    target = min(1.0, level * (total + 1.0) / total) if finite_sample_correction else level
    order = np.argsort(s, kind="mergesort")
    cumulative = np.cumsum(w[order]) / total
    idx = int(np.searchsorted(cumulative, target, side="left"))
    idx = min(idx, len(s) - 1)
    return float(s[order[idx]])
