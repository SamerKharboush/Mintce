"""trustbioeval — trust evaluation for the discovery platform.

Phase 1 provides dataset/model card schemas, the metrics suite, bootstrap CIs,
five-seed aggregation and risk-coverage curves. Later runs add calibration,
uncertainty, leakage audit and contamination probe.
"""

from trustbioeval.cards import validate_dataset_card, validate_model_card
from trustbioeval.metrics import (
    auprc,
    auroc,
    brier_score,
    expected_calibration_error,
    mae,
    mcc,
    r2,
    rmse,
    spearman,
)
from trustbioeval.risk_coverage import risk_coverage_curve
from trustbioeval.statistics import N_SEEDS, SeedAggregation, aggregate_seeds, bootstrap_ci

__all__ = [
    "N_SEEDS",
    "SeedAggregation",
    "aggregate_seeds",
    "auprc",
    "auroc",
    "bootstrap_ci",
    "brier_score",
    "expected_calibration_error",
    "mae",
    "mcc",
    "r2",
    "risk_coverage_curve",
    "rmse",
    "spearman",
    "validate_dataset_card",
    "validate_model_card",
]