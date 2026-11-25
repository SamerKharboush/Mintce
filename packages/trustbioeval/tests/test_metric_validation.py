"""Ticket 06: invalid probabilities and missing labels are handled explicitly.

These tests exist because the first implementation validated only the calibration
metrics; AUROC, AUPRC and MCC silently cast a NaN label to a garbage integer and failed
later with a misleading error from scikit-learn.

The contracts differ on purpose and the tests pin that difference:

* rank-based metrics (AUROC, AUPRC) accept ANY finite real score, including logits,
  because only the ordering affects the result;
* calibration metrics (Brier, ECE) require [0, 1], because they compare a probability
  against an observed frequency.

A future refactor that "helpfully" applies the [0, 1] rule to AUROC would reject valid
model output, so the permissive case is asserted as firmly as the strict one.
"""

from __future__ import annotations

import numpy as np
import pytest

from trustbioeval.metrics import (
    auprc,
    auroc,
    brier_score,
    expected_calibration_error,
    mcc,
)

Y = np.array([0, 1, 0, 1, 1, 0])
P_OK = np.array([0.1, 0.9, 0.3, 0.7, 0.8, 0.2])
LOGITS = np.array([-2.2, 2.2, -0.8, 0.9, 1.4, -1.4])
Y_NAN = np.array([0, 1, np.nan, 1, 1, 0])


# --- missing labels raise, in every metric ------------------------------------------
@pytest.mark.parametrize(
    ("fn", "second"),
    [(auroc, P_OK), (auprc, P_OK), (brier_score, P_OK), (expected_calibration_error, P_OK)],
)
def test_nan_label_raises(fn, second):
    with pytest.raises(ValueError, match="NaN or Inf"):
        fn(Y_NAN, second)


def test_nan_label_raises_in_mcc():
    with pytest.raises(ValueError, match="NaN or Inf"):
        mcc(Y_NAN, (P_OK > 0.5).astype(int))


def test_nan_label_is_not_cast_to_garbage_integer():
    """The regression this file exists for: NaN must not survive as an int label."""
    with pytest.raises(ValueError):
        auroc(Y_NAN, P_OK)
    # And the error must be ours, naming the real cause, not sklearn's multi_class message.
    try:
        auroc(Y_NAN, P_OK)
    except ValueError as exc:
        assert "multi_class" not in str(exc)
        assert "missing labels" in str(exc)


# --- non-finite scores raise ---------------------------------------------------------
def test_nan_score_raises():
    bad = np.array([0.1, np.nan, 0.3, 0.7, 0.8, 0.2])
    with pytest.raises(ValueError, match="no defined rank"):
        auroc(Y, bad)


def test_inf_score_raises():
    bad = np.array([0.1, np.inf, 0.3, 0.7, 0.8, 0.2])
    with pytest.raises(ValueError, match="no defined rank"):
        auprc(Y, bad)


# --- rank-based metrics accept out-of-range scores (deliberate) ---------------------
def test_auroc_accepts_logits_because_it_is_rank_based():
    """A logit is valid AUROC input; rejecting it would be a scientific error."""
    assert auroc(Y, LOGITS) == pytest.approx(auroc(Y, P_OK))


def test_auprc_accepts_logits():
    value = auprc(Y, LOGITS)
    assert 0.0 <= value <= 1.0


def test_auroc_is_invariant_under_monotonic_rescaling():
    """Rank invariance, stated as a property: scaling and shifting cannot change AUROC."""
    assert auroc(Y, P_OK * 100.0 - 50.0) == pytest.approx(auroc(Y, P_OK))


# --- calibration metrics reject out-of-range probabilities --------------------------
@pytest.mark.parametrize("fn", [brier_score, expected_calibration_error])
def test_calibration_rejects_probabilities_above_one(fn):
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        fn(Y, np.array([0.1, 1.4, 0.3, 0.7, 0.8, 0.2]))


@pytest.mark.parametrize("fn", [brier_score, expected_calibration_error])
def test_calibration_rejects_negative_probabilities(fn):
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        fn(Y, np.array([0.1, 0.9, -0.3, 0.7, 0.8, 0.2]))


def test_calibration_error_message_names_the_likely_cause():
    """The message must help: logits-for-probabilities is the common real mistake."""
    try:
        brier_score(Y, LOGITS)
    except ValueError as exc:
        assert "logits" in str(exc)


# --- length mismatch -----------------------------------------------------------------
@pytest.mark.parametrize("fn", [auroc, auprc, brier_score])
def test_length_mismatch_raises(fn):
    with pytest.raises(ValueError, match="same length"):
        fn(Y, P_OK[:-1])


# --- empty input ---------------------------------------------------------------------
def test_empty_labels_raise():
    with pytest.raises(ValueError, match="empty"):
        auroc(np.array([]), np.array([]))
