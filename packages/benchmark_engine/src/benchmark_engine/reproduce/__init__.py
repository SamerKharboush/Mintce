"""Phase 1 reproducibility gate (ticket 11).

Invariant: one command rebuilds curation, all five splits, the leakage audit, the lookup
probe, a leaderboard row and the artifact set from frozen config, then verifies the rebuilt
canonical manifests and reports against a committed baseline. Import the CLI module
directly with ``python -m benchmark_engine.reproduce.gate``.
"""
