"""Five-seed aggregation protocol (spec §5.4, brief §4).

Invariant: aggregate = mean ± std over seeds; per-seed values retained. This helper exists
so later runs cannot invent their own aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Project-wide seed count (spec §5.4).
N_SEEDS: int = 5


@dataclass
class SeedAggregation:
    """Result of aggregating metrics over five seeds.

    Invariants:
    - ``per_seed`` retains every seed's value (never discarded).
    - ``mean`` and ``std`` are computed over ``per_seed``.
    - ``n_seeds`` matches the number of values provided.
    """

    per_seed: list[float]
    mean: float
    std: float
    n_seeds: int

    def __post_init__(self) -> None:
        if len(self.per_seed) != self.n_seeds:
            raise ValueError("per_seed length does not match n_seeds")
        arr = np.asarray(self.per_seed, dtype=float)
        self.mean = float(arr.mean())
        self.std = float(arr.std(ddof=1)) if self.n_seeds > 1 else 0.0


def aggregate_seeds(values: list[float]) -> SeedAggregation:
    """Aggregate per-seed metric values into mean ± std.

    Invariant: per-seed values are retained in ``per_seed``; mean and std are derived.
    """
    if not values:
        raise ValueError("Cannot aggregate empty seed list")
    return SeedAggregation(per_seed=list(values), mean=0.0, std=0.0, n_seeds=len(values))