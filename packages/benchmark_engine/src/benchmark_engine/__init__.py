"""benchmark_engine — hard-split benchmark engine.

Provides the five-way split engine (random, scaffold, cluster, temporal,
structural-frontier), the leakage audit, the trivial-lookup contamination probe, the
generalisation-ordered leaderboard and the benchmark artifact set.

Every piece here is a release gate: the audit's ``audit_status`` is a hard pass/fail, and
the probe exists to prove the benchmark is not trivially solvable rather than to praise a
model. All numbers in reports are measured, never literals.
"""

from benchmark_engine.contamination import (
    DEFAULT_LOOKUP_MATCH_TOLERANCE,
    LookupMatchRule,
    TrivialLookupProbe,
    run_contamination_probe,
)
from benchmark_engine.leaderboard import (
    ARTIFACT_FILENAMES,
    LEADERBOARD_COLUMNS,
    LeaderboardRow,
    build_artifact_set,
    build_leaderboard,
    write_artifact_set,
)
from benchmark_engine.leakage import LeakageAudit, audit_split, run_leakage_audit
from benchmark_engine.splits import (
    DEFAULT_CLUSTER_CUTOFF,
    DISTANCE_STRATEGIES,
    SplitManifest,
    SplitResult,
    build_manifest,
    cluster_split,
    cluster_split_sensitivity,
    frontier_split,
    random_split,
    scaffold_split,
    temporal_split,
)

__version__ = "0.1.0"

__all__ = [
    "ARTIFACT_FILENAMES",
    "DEFAULT_CLUSTER_CUTOFF",
    "DEFAULT_LOOKUP_MATCH_TOLERANCE",
    "DISTANCE_STRATEGIES",
    "LEADERBOARD_COLUMNS",
    "LeaderboardRow",
    "LeakageAudit",
    "LookupMatchRule",
    "SplitManifest",
    "SplitResult",
    "TrivialLookupProbe",
    "audit_split",
    "build_artifact_set",
    "build_leaderboard",
    "build_manifest",
    "cluster_split",
    "cluster_split_sensitivity",
    "frontier_split",
    "random_split",
    "run_contamination_probe",
    "run_leakage_audit",
    "scaffold_split",
    "temporal_split",
    "write_artifact_set",
]