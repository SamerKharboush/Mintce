"""Five-way split engine (spec §5.1, bp §4.2).

Five splits: random, scaffold, cluster, temporal, structural-frontier.
Each emits a reproducible manifest. Grouping rules take precedence over 80/10/10.
"""

from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.cluster_split import (
    DEFAULT_CLUSTER_CUTOFF,
    cluster_split,
    cluster_split_sensitivity,
)
from benchmark_engine.splits.frontier_split import DISTANCE_STRATEGIES, frontier_split
from benchmark_engine.splits.manifest import SplitManifest, build_manifest
from benchmark_engine.splits.random_split import random_split
from benchmark_engine.splits.scaffold_split import scaffold_split
from benchmark_engine.splits.temporal_split import temporal_split

__all__ = [
    "DEFAULT_CLUSTER_CUTOFF",
    "DISTANCE_STRATEGIES",
    "SplitManifest",
    "SplitResult",
    "build_manifest",
    "cluster_split",
    "cluster_split_sensitivity",
    "frontier_split",
    "random_split",
    "scaffold_split",
    "temporal_split",
]