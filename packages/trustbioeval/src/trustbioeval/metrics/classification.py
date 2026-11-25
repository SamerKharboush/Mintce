"""Classification metrics: AUROC, AUPRC, MCC (spec §5.1, bp §6.1).

All metrics validated against known fixtures. AUPRC convention is explicit (see below).

AUPRC convention
----------------
We use **average precision** (AP), which is the area under the precision-recall curve
computed via trapezoidal interpolation over the sorted-by-score points, matching
scikit-learn's ``average_precision_score``. This differs from the ``auc(recall, precision)``
trapezoidal rule in some older implementations. The convention is stated here and asserted
in tests so a later refactor cannot silently switch conventions.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)

from ._validation import validate_labels, validate_same_length, validate_scores


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve.

    Invariants: both classes must be present; labels must be binary and non-missing;
    scores must be finite. The score RANGE is unconstrained -- AUROC is rank-based, so
    logits and raw decision values are valid input.
    """
    validate_same_length(y_true, y_score)
    y_true = validate_labels(y_true)
    y_score = validate_scores(y_score)
    if len(np.unique(y_true)) < 2:
        raise ValueError("AUROC requires both positive and negative classes")
    return float(roc_auc_score(y_true, y_score))


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision convention).

    Uses sklearn's ``average_precision_score``: AP = sum_n (R_n - R_{n-1}) * P_n,
    computed over the sorted-by-score points. This is the **average-precision** convention,
    not trapezoidal interpolation of the PR curve.

    Invariants: both classes must be present; labels must be binary and non-missing;
    scores must be finite. The score RANGE is unconstrained (rank-based metric).
    """
    validate_same_length(y_true, y_score)
    y_true = validate_labels(y_true)
    y_score = validate_scores(y_score)
    if len(np.unique(y_true)) < 2:
        raise ValueError("AUPRC requires both positive and negative classes")
    return float(average_precision_score(y_true, y_score))


def mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews correlation coefficient.

    Invariant: both labels and predictions must be binary and non-missing. MCC takes
    hard predictions, not scores, so both arguments go through the label contract.
    """
    validate_same_length(y_true, y_pred)
    y_true = validate_labels(y_true)
    y_pred = validate_labels(y_pred)
    return float(matthews_corrcoef(y_true, y_pred))