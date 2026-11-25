# Benchmark leaderboard schema and report artifacts

Status: ready-for-agent

Outcome: a leaderboard schema and a reproducible benchmark-run artifact set exist, organised
around generalisation rather than one overall score.

Acceptance criteria:
- [ ] Leaderboard columns: endpoint, split, model, model_version, seed, metric, value, ci_low,
      ci_high, n_train, n_test, applicability_domain_summary, abstention_coverage,
      dataset_version, split_manifest_hash (spec §5.3).
- [ ] Ordered by generalisation, not one overall score (bp §6.2).
- [ ] Every row references an immutable experiment and model version.
- [ ] Benchmark-run artifact set: dataset_card, model_cards, protocol.yaml, split_manifest,
      metrics.json, predictions.parquet, confidence_intervals.json, calibration_report,
      risk_coverage.csv, leakage_audit.json, environment.lock, report.md (bp §6.4).
- [ ] Five seeds aggregated as mean +/- std; per-seed predictions retained (spec §5.4).

Files it touches:
- `packages/benchmark_engine/src/benchmark_engine/leaderboard/`, `reports/`, tests.

Blocked by: 06, 07.