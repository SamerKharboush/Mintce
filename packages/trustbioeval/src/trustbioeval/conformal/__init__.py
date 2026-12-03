"""Conformal prediction arms (spec §4.3, §4.4, brief §2).

``split`` is the exchangeability-only baseline arm. ``weighted`` is the production
shift-aware arm. Both share the same weighted-quantile convention via ``_quantile``.
"""

from trustbioeval.conformal._quantile import weighted_quantile
from trustbioeval.conformal.split import classification_sets, regression_intervals
from trustbioeval.conformal.weighted import (
    WeightedConformal,
    kmm_weights,
    label_shift_weights,
)

__all__ = [
    "WeightedConformal",
    "classification_sets",
    "kmm_weights",
    "label_shift_weights",
    "regression_intervals",
    "weighted_quantile",
]
