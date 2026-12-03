"""Bootstrap confidence intervals with grouped resampling (spec §5.4, bp §6.1).

Invariant: grouped resampling resamples groups (not rows) when observations are correlated.
Reproduces under a fixed seed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def bootstrap_ci(
    values: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval.

    Parameters
    ----------
    values : 1-D array of metric values (e.g. per-compound errors).
    statistic : function computing the metric from a sample. Default: mean.
    n_bootstrap : number of bootstrap resamples.
    alpha : significance level (default 0.05 => 95% CI).
    seed : random seed for reproducibility.
    groups : optional group labels. If provided, resampling is **grouped** — whole groups
        are resampled with replacement, not individual rows. This is required when
        observations are correlated (e.g. repeated measurements on the same compound).

    Returns
    -------
    (point_estimate, ci_low, ci_high)

    Invariant: same seed + same input => identical CI. Grouped resampling resamples groups.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        raise ValueError("Cannot bootstrap empty array")

    rng = np.random.RandomState(seed)
    point = float(statistic(values))

    if groups is not None:
        groups = np.asarray(groups)
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)
        # Map each group to its indices.
        group_indices = {g: np.where(groups == g)[0] for g in unique_groups}
        boot_stats = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
            sampled_idx = np.concatenate([group_indices[g] for g in sampled_groups])
            boot_stats[b] = statistic(values[sampled_idx])
    else:
        boot_stats = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            idx = rng.randint(0, n, size=n)
            boot_stats[b] = statistic(values[idx])

    ci_low = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    return point, ci_low, ci_high