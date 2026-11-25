"""Generalisation-ordered leaderboard (ticket 10, spec §5.3, bp §6.2).

Schema columns are exactly those in spec §5.3 / ticket 10 -- no additions, no renames:

    endpoint, split, model, model_version, seed, metric, value, ci_low, ci_high,
    n_train, n_test, applicability_domain_summary, abstention_coverage,
    dataset_version, split_manifest_hash

Two design requirements carry weight:

**Ordered by generalisation, not one overall score** (bp §6.2).
    There is deliberately no ``score`` column and no function that returns a single scalar
    ranking. ``build_leaderboard`` returns rows grouped by ``endpoint`` and, within an
    endpoint, ordered by a *split difficulty order* (random < scaffold < cluster <
    temporal < structural_frontier) so the reader meets the harder splits first, and within
    a split by ``model``. The ordering key is the split's position in ``SPLIT_DIFFICULTY_ORDER``,
    a named, reviewable list -- not a computed composite. Making a one-number ranking
    awkward is the point: a caller who wants "the best model" must pick a split and a metric
    explicitly, and the API gives them no scalar to grab.

**Every row references an immutable experiment and model version.**
    A row is invalid unless ``model_version`` is a non-empty string AND ``split_manifest_hash``
    is a 64-hex SHA-256 (the immutable experiment reference). ``LeaderboardRow.__post_init__``
    raises on a row whose provenance cannot be resolved, and ``build_leaderboard`` refuses
    to emit a row that fails validation.

Five seeds aggregate as mean +/- std with per-seed values retained (spec §5.4). Aggregation
uses ``trustbioeval.statistics.aggregate_seeds`` -- the existing helper, not a new one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from trustbioeval.statistics import SeedAggregation, aggregate_seeds

#: Exact leaderboard columns (spec §5.3, ticket 10). Order is the column order.
LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "endpoint",
    "split",
    "model",
    "model_version",
    "seed",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "n_train",
    "n_test",
    "applicability_domain_summary",
    "abstention_coverage",
    "dataset_version",
    "split_manifest_hash",
)

#: Named split difficulty order (bp §6.2). Harder splits sort first. Reviewable, not computed.
SPLIT_DIFFICULTY_ORDER: tuple[str, ...] = (
    "structural_frontier",
    "temporal",
    "cluster",
    "scaffold",
    "random",
)

_HEX64 = set("0123456789abcdef")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and set(value.lower()) <= _HEX64


@dataclass
class LeaderboardRow:
    """One leaderboard row. Immutable experiment + model version required.

    Invariant: ``model_version`` is non-empty and ``split_manifest_hash`` is a 64-hex SHA-256.
    A row that fails either is rejected at construction -- provenance is not optional.
    """

    endpoint: str
    split: str
    model: str
    model_version: str
    seed: int
    metric: str
    value: float
    ci_low: float
    ci_high: float
    n_train: int
    n_test: int
    applicability_domain_summary: str
    abstention_coverage: float
    dataset_version: str
    split_manifest_hash: str

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("LeaderboardRow rejected: model_version is empty")
        if not _is_sha256(self.split_manifest_hash):
            raise ValueError(
                "LeaderboardRow rejected: split_manifest_hash must be a 64-hex SHA-256 "
                f"(immutable experiment reference); got {self.split_manifest_hash!r}"
            )
        if not (0.0 <= self.abstention_coverage <= 1.0):
            raise ValueError("abstention_coverage must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {col: getattr(self, col) for col in LEADERBOARD_COLUMNS}


@dataclass
class SeedSeries:
    """Per-seed metric values for one (endpoint, split, model, metric) with CI.

    Invariant: ``per_seed`` retains every seed's value; ``mean``/``std`` come from
    ``aggregate_seeds`` and are never recomputed here.
    """

    endpoint: str
    split: str
    model: str
    model_version: str
    metric: str
    n_train: int
    n_test: int
    applicability_domain_summary: str
    abstention_coverage: float
    dataset_version: str
    split_manifest_hash: str
    per_seed: list[float]
    ci_low: float
    ci_high: float
    aggregation: SeedAggregation

    def to_rows(self) -> list[LeaderboardRow]:
        """One row per seed (spec §5.4: per-seed values retained).

        Invariant: the row's ``seed`` is the seed's index and ``value`` is that seed's
        measured metric; ``ci_low``/``ci_high`` are the aggregate interval, identical
        across the seed rows of one series.
        """
        rows: list[LeaderboardRow] = []
        for seed_idx, seed_value in enumerate(self.per_seed):
            rows.append(
                LeaderboardRow(
                    endpoint=self.endpoint,
                    split=self.split,
                    model=self.model,
                    model_version=self.model_version,
                    seed=seed_idx,
                    metric=self.metric,
                    value=float(seed_value),
                    ci_low=self.ci_low,
                    ci_high=self.ci_high,
                    n_train=self.n_train,
                    n_test=self.n_test,
                    applicability_domain_summary=self.applicability_domain_summary,
                    abstention_coverage=self.abstention_coverage,
                    dataset_version=self.dataset_version,
                    split_manifest_hash=self.split_manifest_hash,
                )
            )
        return rows


def build_leaderboard(
    series: list[SeedSeries],
) -> list[LeaderboardRow]:
    """Build the leaderboard, ordered by generalisation not one overall score.

    Ordering: endpoint (ascending), then split by ``SPLIT_DIFFICULTY_ORDER`` (hardest
    first), then model (ascending), then seed (ascending). There is no scalar score column
    and no ranking function -- a caller must choose a split and metric explicitly.

    Invariant: every emitted row passed :class:`LeaderboardRow` validation, so every row
    references an immutable experiment hash and a model version. One row per seed is
    emitted so per-seed values are retained (spec §5.4).
    """
    split_rank = {s: i for i, s in enumerate(SPLIT_DIFFICULTY_ORDER)}

    def sort_key(s: SeedSeries) -> tuple[str, int, str]:
        return (s.endpoint, split_rank.get(s.split, len(split_rank)), s.model)

    rows: list[LeaderboardRow] = []
    for s in sorted(series, key=sort_key):
        agg = s.aggregation
        if len(agg.per_seed) != len(s.per_seed):
            raise ValueError("aggregation/per_seed length mismatch")
        rows.extend(s.to_rows())
    return rows


    def to_rows(self) -> list[LeaderboardRow]:
        """One row per seed (spec §5.4: per-seed values retained).

        Invariant: the row's ``seed`` is the seed's index and ``value`` is that seed's
        measured metric; ``ci_low``/``ci_high`` are the aggregate interval, identical
        across the seed rows of one series.
        """
        rows: list[LeaderboardRow] = []
        for seed_idx, seed_value in enumerate(self.per_seed):
            rows.append(
                LeaderboardRow(
                    endpoint=self.endpoint,
                    split=self.split,
                    model=self.model,
                    model_version=self.model_version,
                    seed=seed_idx,
                    metric=self.metric,
                    value=float(seed_value),
                    ci_low=self.ci_low,
                    ci_high=self.ci_high,
                    n_train=self.n_train,
                    n_test=self.n_test,
                    applicability_domain_summary=self.applicability_domain_summary,
                    abstention_coverage=self.abstention_coverage,
                    dataset_version=self.dataset_version,
                    split_manifest_hash=self.split_manifest_hash,
                )
            )
        return rows


def aggregate_series(
    *,
    endpoint: str,
    split: str,
    model: str,
    model_version: str,
    metric: str,
    n_train: int,
    n_test: int,
    applicability_domain_summary: str,
    abstention_coverage: float,
    dataset_version: str,
    split_manifest_hash: str,
    per_seed: list[float],
    ci_low: float,
    ci_high: float,
) -> SeedSeries:
    """Aggregate five-seed values with the existing helper (spec §5.4)."""
    agg = aggregate_seeds(per_seed)
    return SeedSeries(
        endpoint=endpoint,
        split=split,
        model=model,
        model_version=model_version,
        metric=metric,
        n_train=n_train,
        n_test=n_test,
        applicability_domain_summary=applicability_domain_summary,
        abstention_coverage=abstention_coverage,
        dataset_version=dataset_version,
        split_manifest_hash=split_manifest_hash,
        per_seed=list(per_seed),
        ci_low=ci_low,
        ci_high=ci_high,
        aggregation=agg,
    )


def leaderboard_to_json(rows: list[LeaderboardRow]) -> str:
    return json.dumps([r.to_dict() for r in rows], indent=2)