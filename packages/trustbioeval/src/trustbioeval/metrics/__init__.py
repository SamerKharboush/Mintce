"""Evaluation metrics library (spec §5.1, §10, bp §6.1).

Every metric tested against known fixtures. Invalid inputs raise with clear messages.
"""

from trustbioeval.metrics.calibration import brier_score, expected_calibration_error
from trustbioeval.metrics.classification import auprc, auroc, mcc
from trustbioeval.metrics.regression import mae, r2, rmse, spearman

__all__ = [
    "auprc",
    "auroc",
    "brier_score",
    "expected_calibration_error",
    "mae",
    "mcc",
    "r2",
    "rmse",
    "spearman",
]