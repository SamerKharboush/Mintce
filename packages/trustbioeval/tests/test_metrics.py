"""Tests for the metrics library (ticket 06, spec §10, bp §6.1, §11.2).

Every metric tested against known fixtures with derivable answers.
"""

from __future__ import annotations

import numpy as np
import pytest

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


# ---------------------------------------------------------------------------
# AUROC — known fixture
# ---------------------------------------------------------------------------

class TestAUROC:
    def test_perfect_classifier(self) -> None:
        """Perfect separation => AUROC = 1.0."""
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        assert auroc(y_true, y_score) == 1.0

    def test_random_classifier(self) -> None:
        """Random scores => AUROC ≈ 0.5."""
        y_true = np.array([0, 1, 0, 1])
        y_score = np.array([0.5, 0.5, 0.5, 0.5])
        # With all tied scores, AUROC = 0.5.
        assert abs(auroc(y_true, y_score) - 0.5) < 1e-9

    def test_known_value(self) -> None:
        """Known AUROC from a small fixture.

        y_true = [0, 0, 1, 1], y_score = [0.1, 0.4, 0.35, 0.8]
        Pairs: (0.1,0.35)=correct, (0.1,0.8)=correct, (0.4,0.35)=wrong, (0.4,0.8)=correct
        AUROC = 3/4 = 0.75
        """
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.4, 0.35, 0.8])
        assert abs(auroc(y_true, y_score) - 0.75) < 1e-9

    def test_single_class_raises(self) -> None:
        with pytest.raises(ValueError, match="both"):
            auroc(np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9]))


# ---------------------------------------------------------------------------
# AUPRC — known fixture, convention explicit
# ---------------------------------------------------------------------------

class TestAUPRC:
    def test_perfect_classifier(self) -> None:
        """Perfect separation => AUPRC = 1.0."""
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        assert abs(auprc(y_true, y_score) - 1.0) < 1e-9

    def test_known_value(self) -> None:
        """Known AUPRC (average precision) from a small fixture.

        y_true = [0, 0, 1, 1], y_score = [0.1, 0.4, 0.35, 0.8]
        Sorted by score descending: (1,0.8), (0,0.4), (1,0.35), (0,0.1)
        Precision at each threshold:
          - score >= 0.8: TP=1, FP=0 => P=1.0, R=0.5
          - score >= 0.4: TP=1, FP=1 => P=0.5, R=0.5
          - score >= 0.35: TP=2, FP=1 => P=2/3, R=1.0
          - score >= 0.1: TP=2, FP=2 => P=0.5, R=1.0
        AP = sum (R_n - R_{n-1}) * P_n
           = (0.5 - 0) * 1.0 + (1.0 - 0.5) * (2/3)
           = 0.5 + 0.333... = 0.8333...
        """
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.4, 0.35, 0.8])
        expected = 0.5 * 1.0 + 0.5 * (2.0 / 3.0)
        assert abs(auprc(y_true, y_score) - expected) < 1e-9

    def test_convention_is_average_precision(self) -> None:
        """AUPRC uses average-precision convention, not trapezoidal.

        For this fixture, AP and trapezoidal AUC give different values.
        y_true = [0, 1, 0, 1], y_score = [0.9, 0.8, 0.7, 0.6]
        AP: sorted desc: (1,0.9), (1,0.8), (0,0.7), (1,0.6)
          - >= 0.9: P=1/1=1.0, R=1/3
          - >= 0.8: P=2/2=1.0, R=2/3
          - >= 0.7: P=2/3, R=2/3
          - >= 0.6: P=3/4, R=3/4... wait, labels are [0,1,0,1]
        Let me recalculate:
          y_true = [0, 1, 0, 1], y_score = [0.9, 0.8, 0.7, 0.6]
          Sorted desc: (0,0.9), (1,0.8), (0,0.7), (1,0.6)
          - >= 0.9: TP=0, FP=1 => P=0, R=0
          - >= 0.8: TP=1, FP=1 => P=0.5, R=0.5
          - >= 0.7: TP=1, FP=2 => P=1/3, R=0.5
          - >= 0.6: TP=2, FP=2 => P=0.5, R=1.0
        AP = (0.5-0)*0.5 + (1.0-0.5)*0.5 = 0.25 + 0.25 = 0.5
        Trapezoidal would give a different value.
        """
        y_true = np.array([0, 1, 0, 1])
        y_score = np.array([0.9, 0.8, 0.7, 0.6])
        ap = auprc(y_true, y_score)
        # AP = 0.5 for this fixture.
        assert abs(ap - 0.5) < 1e-9

    def test_single_class_raises(self) -> None:
        with pytest.raises(ValueError, match="both"):
            auprc(np.array([0, 0, 0]), np.array([0.1, 0.5, 0.9]))


# ---------------------------------------------------------------------------
# MCC — known fixture
# ---------------------------------------------------------------------------

class TestMCC:
    def test_perfect_prediction(self) -> None:
        """Perfect predictions => MCC = 1.0."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        assert abs(mcc(y_true, y_pred) - 1.0) < 1e-9

    def test_all_wrong(self) -> None:
        """All wrong => MCC = -1.0."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        assert abs(mcc(y_true, y_pred) - (-1.0)) < 1e-9

    def test_known_value(self) -> None:
        """Known MCC from a small fixture.

        y_true = [1, 1, 0, 0], y_pred = [1, 0, 1, 0]
        TP=1, TN=1, FP=1, FN=1
        MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
            = (1*1 - 1*1) / sqrt(2*2*2*2) = 0 / 4 = 0.0
        """
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 0, 1, 0])
        assert abs(mcc(y_true, y_pred) - 0.0) < 1e-9


# ---------------------------------------------------------------------------
# Regression metrics — known fixtures
# ---------------------------------------------------------------------------

class TestRegressionMetrics:
    def test_mae_known(self) -> None:
        """MAE from known fixture.

        y_true = [1, 2, 3], y_pred = [1.5, 2.5, 2]
        Errors: 0.5, 0.5, 1.0 => MAE = 2.0/3
        """
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 2.0])
        assert abs(mae(y_true, y_pred) - 2.0 / 3.0) < 1e-9

    def test_rmse_known(self) -> None:
        """RMSE from known fixture.

        y_true = [1, 2, 3], y_pred = [1.5, 2.5, 2]
        Squared errors: 0.25, 0.25, 1.0 => MSE = 1.5/3 = 0.5 => RMSE = sqrt(0.5)
        """
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 2.0])
        assert abs(rmse(y_true, y_pred) - np.sqrt(0.5)) < 1e-9

    def test_r2_known(self) -> None:
        """R² from known fixture.

        y_true = [1, 2, 3], y_pred = [1, 2, 3] => R² = 1.0 (perfect)
        """
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        assert abs(r2(y_true, y_pred) - 1.0) < 1e-9

    def test_r2_known_imperfect(self) -> None:
        """R² from known imperfect fixture.

        y_true = [1, 2, 3, 4], y_pred = [1, 2, 3, 4] => R² = 1.0
        y_true = [1, 2, 3, 4], y_pred = [2, 2, 4, 4]
        SS_res = (1-2)^2 + (2-2)^2 + (3-4)^2 + (4-4)^2 = 1+0+1+0 = 2
        SS_tot = (1-2.5)^2 + (2-2.5)^2 + (3-2.5)^2 + (4-2.5)^2 = 2.25+0.25+0.25+2.25 = 5
        R² = 1 - 2/5 = 0.6
        """
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([2.0, 2.0, 4.0, 4.0])
        assert abs(r2(y_true, y_pred) - 0.6) < 1e-9

    def test_spearman_known(self) -> None:
        """Spearman from known fixture.

        y_true = [1, 2, 3, 4], y_pred = [1, 2, 3, 4] => rho = 1.0
        """
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0])
        assert abs(spearman(y_true, y_pred) - 1.0) < 1e-9

    def test_spearman_known_imperfect(self) -> None:
        """Spearman from known imperfect fixture.

        y_true = [1, 2, 3, 4], y_pred = [1, 3, 2, 4]
        Ranks: y_true = [1,2,3,4], y_pred = [1,3,2,4]
        d^2 = [0, 1, 1, 0] => sum_d2 = 2
        rho = 1 - 6*sum_d2 / (n*(n^2-1)) = 1 - 12/(4*15) = 1 - 12/60 = 1 - 0.2 = 0.8
        """
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 3.0, 2.0, 4.0])
        assert abs(spearman(y_true, y_pred) - 0.8) < 1e-9


# ---------------------------------------------------------------------------
# Brier and ECE — calibrated vs miscalibrated
# ---------------------------------------------------------------------------

class TestCalibration:
    def test_brier_known(self) -> None:
        """Brier score from known fixture.

        y_true = [0, 1], y_prob = [0.1, 0.9]
        Brier = mean((0.1-0)^2, (0.9-1)^2) = mean(0.01, 0.01) = 0.01
        """
        y_true = np.array([0, 1])
        y_prob = np.array([0.1, 0.9])
        assert abs(brier_score(y_true, y_prob) - 0.01) < 1e-9

    def test_brier_perfect(self) -> None:
        """Perfect predictions => Brier = 0."""
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.0, 1.0, 0.0, 1.0])
        assert brier_score(y_true, y_prob) == 0.0

    def test_ece_calibrated_vs_miscalibrated(self) -> None:
        """ECE near zero for calibrated, clearly larger for overconfident.

        Fixture 1 (calibrated): 100 samples, 50% positive rate.
          y_prob = 0.5 for all, y_true has exactly 50% ones.
          In each bin, accuracy ≈ confidence => ECE ≈ 0.

        Fixture 2 (overconfident): same base rate but probabilities pushed to extremes.
          y_prob = 0.9 for all predicted positive, 0.1 for all predicted negative,
          but with 50% actual positive rate.
          The model is overconfident => ECE is large.
        """
        rng = np.random.RandomState(42)
        n = 1000

        # Calibrated: probabilities match base rate.
        y_cal = rng.randint(0, 2, size=n)
        p_cal = np.full(n, 0.5)
        ece_cal = expected_calibration_error(y_cal, p_cal)

        # Miscalibrated (overconfident): model always predicts 0.9 regardless of the true
        # 50% base rate. Confidence (0.9) far exceeds accuracy (0.5) => large ECE.
        p_mis = np.full(n, 0.9)
        ece_mis = expected_calibration_error(y_cal, p_mis)

        assert ece_cal < 0.05, f"Calibrated ECE too high: {ece_cal}"
        assert ece_mis > 0.3, f"Miscalibrated ECE too low: {ece_mis}"
        assert ece_mis > ece_cal * 5, "Miscalibrated ECE not clearly larger"

    def test_ece_known_value(self) -> None:
        """ECE from a tiny known fixture.

        y_true = [0, 0, 1, 1], y_prob = [0.1, 0.2, 0.8, 0.9]
        10 bins: all fall in bin 0 (0.1, 0.2) or bin 8 (0.8, 0.9).
        Bin 0: n=2, acc=0.0, conf=0.15 => |0-0.15| = 0.15
        Bin 8: n=2, acc=1.0, conf=0.85 => |1-0.85| = 0.15
        ECE = (2/4)*0.15 + (2/4)*0.15 = 0.15
        """
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        ece = expected_calibration_error(y_true, y_prob)
        assert abs(ece - 0.15) < 1e-9

    def test_invalid_probabilities_raise(self) -> None:
        """Probabilities outside [0,1] raise with clear message."""
        with pytest.raises(ValueError, match="outside"):
            brier_score(np.array([0, 1]), np.array([0.5, 1.5]))

    def test_nan_probabilities_raise(self) -> None:
        """NaN probabilities raise."""
        with pytest.raises(ValueError, match="NaN"):
            brier_score(np.array([0, 1]), np.array([0.5, np.nan]))

    def test_missing_labels_raise(self) -> None:
        """NaN in labels raises."""
        with pytest.raises(ValueError, match="NaN"):
            brier_score(np.array([0, np.nan]), np.array([0.5, 0.5]))

    def test_non_binary_labels_raise(self) -> None:
        """Non-binary labels raise."""
        with pytest.raises(ValueError, match="binary"):
            brier_score(np.array([0, 2]), np.array([0.5, 0.5]))