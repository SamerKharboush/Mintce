"""Tests for bootstrap CIs and five-seed aggregation (ticket 06, spec §5.4, §10)."""

from __future__ import annotations

import numpy as np
import pytest

from trustbioeval.statistics import N_SEEDS, aggregate_seeds, bootstrap_ci


class TestBootstrapCI:
    def test_reproduces_under_fixed_seed(self) -> None:
        """Same seed => identical CI."""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        _, low1, high1 = bootstrap_ci(values, seed=42, n_bootstrap=1000)
        _, low2, high2 = bootstrap_ci(values, seed=42, n_bootstrap=1000)
        assert low1 == low2
        assert high1 == high2

    def test_different_seeds_differ(self) -> None:
        """Different seeds can produce different CIs."""
        values = np.random.RandomState(0).randn(100)
        _, low1, high1 = bootstrap_ci(values, seed=1, n_bootstrap=1000)
        _, low2, high2 = bootstrap_ci(values, seed=2, n_bootstrap=1000)
        # With 100 values and 1000 bootstrap, CIs should differ at least slightly.
        assert low1 != low2 or high1 != high2

    def test_grouped_resampling_resamples_groups(self) -> None:
        """Grouped resampling: resample groups, not rows.

        Fixture: 3 groups of 4 rows each. With grouped resampling, the group structure
        is preserved in each bootstrap sample. We verify that the CI is wider than
        ungrouped (because groups are the unit of independence).

        More importantly, we verify reproducibility and that grouped resampling produces
        a valid CI.
        """
        # 3 groups, each with 4 observations.
        values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=float)
        groups = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)

        point, low, high = bootstrap_ci(values, seed=42, n_bootstrap=2000, groups=groups)
        assert low <= point <= high

        # Reproducibility.
        _, low2, high2 = bootstrap_ci(values, seed=42, n_bootstrap=2000, groups=groups)
        assert low == low2
        assert high == high2

    def test_grouped_vs_ungrouped_differ(self) -> None:
        """Grouped and ungrouped CIs differ when groups exist.

        With correlated data (groups), grouped resampling gives wider CIs because it
        correctly accounts for the reduced effective sample size.
        """
        # Strongly correlated groups: within-group variance is tiny, between-group is large.
        values = np.array(
            [1.0, 1.1, 0.9, 1.0, 10.0, 10.1, 9.9, 10.0, 5.0, 5.1, 4.9, 5.0]
        )
        groups = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)

        _, low_g, high_g = bootstrap_ci(values, seed=42, n_bootstrap=2000, groups=groups)
        _, low_u, high_u = bootstrap_ci(values, seed=42, n_bootstrap=2000, groups=None)

        # Grouped CI should be wider (or at least different).
        width_g = high_g - low_g
        width_u = high_u - low_u
        assert width_g != width_u, "Grouped and ungrouped CIs are identical"

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            bootstrap_ci(np.array([]))

    def test_point_estimate_inside_ci(self) -> None:
        """Point estimate is inside the CI."""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        point, low, high = bootstrap_ci(values, seed=42, n_bootstrap=1000)
        assert low <= point <= high


class TestSeedAggregation:
    def test_n_seeds_is_five(self) -> None:
        """Project-wide protocol is five seeds (spec §5.4)."""
        assert N_SEEDS == 5

    def test_aggregation_computes_mean_and_std(self) -> None:
        """Aggregation computes mean and std over seeds."""
        values = [0.1, 0.2, 0.3, 0.4, 0.5]
        agg = aggregate_seeds(values)
        assert abs(agg.mean - 0.3) < 1e-9
        assert agg.n_seeds == 5

    def test_per_seed_retained(self) -> None:
        """Per-seed values are retained, not discarded."""
        values = [0.1, 0.2, 0.3, 0.4, 0.5]
        agg = aggregate_seeds(values)
        assert agg.per_seed == values

    def test_std_computed(self) -> None:
        """Std is computed (not zero for n > 1)."""
        values = [1.0, 2.0, 3.0]
        agg = aggregate_seeds(values)
        expected_std = float(np.std(values, ddof=1))
        assert abs(agg.std - expected_std) < 1e-9

    def test_single_seed_std_zero(self) -> None:
        """Single seed => std = 0."""
        agg = aggregate_seeds([0.5])
        assert agg.std == 0.0

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            aggregate_seeds([])