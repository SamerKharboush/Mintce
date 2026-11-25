"""Tests for risk-coverage curves (ticket 06, spec §10, bp §11.2).

Risk-coverage curves must be monotonic in coverage by construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from trustbioeval.risk_coverage import risk_coverage_curve


class TestRiskCoverage:
    def test_monotonic_by_construction(self) -> None:
        """Risk is monotonically non-decreasing in coverage.

        Fixture: a mix of confident-correct, confident-wrong, and uncertain predictions.
        The curve must be monotone regardless of the data.
        """
        rng = np.random.RandomState(42)
        n = 200
        y_true = rng.randint(0, 2, size=n)
        # Some confident correct, some confident wrong, some uncertain.
        y_prob = np.where(
            y_true == 1,
            rng.uniform(0.7, 1.0, size=n),
            rng.uniform(0.0, 0.3, size=n),
        )
        # Add some noise (uncertain predictions).
        noise_idx = rng.choice(n, size=20, replace=False)
        y_prob[noise_idx] = rng.uniform(0.3, 0.7, size=20)

        coverages, risks = risk_coverage_curve(y_true, y_prob, n_points=50)

        # Check monotonicity: each risk >= previous.
        for i in range(1, len(risks)):
            assert risks[i] >= risks[i - 1] - 1e-9, (
                f"Risk decreased at coverage {coverages[i]:.2f}: "
                f"{risks[i-1]:.4f} -> {risks[i]:.4f}"
            )

    def test_monotonic_perfect_classifier(self) -> None:
        """Perfect classifier: risk = 0 at all coverages."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.05, 0.95])
        coverages, risks = risk_coverage_curve(y_true, y_prob, n_points=20)
        for r in risks:
            assert r == 0.0

    def test_monotonic_all_wrong(self) -> None:
        """All wrong: risk = 1.0 at all coverages."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.9, 0.8, 0.1, 0.2])
        coverages, risks = risk_coverage_curve(y_true, y_prob, n_points=20)
        for r in risks:
            assert r == 1.0

    def test_coverage_range(self) -> None:
        """Coverages span (0, 1]."""
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8])
        coverages, risks = risk_coverage_curve(y_true, y_prob, n_points=50)
        assert coverages[0] > 0.0
        assert abs(coverages[-1] - 1.0) < 1e-9

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            risk_coverage_curve(np.array([]), np.array([]))

    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            risk_coverage_curve(np.array([0, 1]), np.array([0.1]))

    def test_known_risk_at_full_coverage(self) -> None:
        """At full coverage, risk equals the overall error rate.

        y_true = [0, 1, 0, 1], y_prob = [0.1, 0.9, 0.2, 0.8]
        All correct => error rate = 0.
        """
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8])
        coverages, risks = risk_coverage_curve(y_true, y_prob, n_points=10)
        # At full coverage (last point), risk = overall error rate.
        assert abs(risks[-1] - 0.0) < 1e-9

    def test_known_risk_at_full_coverage_imperfect(self) -> None:
        """At full coverage, risk equals the overall error rate.

        y_true = [0, 1, 0, 1], y_prob = [0.9, 0.1, 0.8, 0.2]
        All wrong (predictions are inverted) => error rate = 1.0.
        """
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.9, 0.1, 0.8, 0.2])
        coverages, risks = risk_coverage_curve(y_true, y_prob, n_points=10)
        assert abs(risks[-1] - 1.0) < 1e-9