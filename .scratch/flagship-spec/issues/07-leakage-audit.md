# Leakage audit suite

Status: ready-for-agent

Outcome: an automatic audit service proves a split is leak-free; it is a release blocker.

Acceptance criteria:
- [ ] Exact parent overlap = 0 across partitions (bp §11.3).
- [ ] Scaffold overlap = 0 in scaffold split; cluster overlap = 0 in cluster split.
- [ ] Near-duplicate pairs reported with threshold and both ids; never silently deleted
      (bp §6.3).
- [ ] Assay/temporal leakage checks; no future obs in temporal train.
- [ ] Preprocessing train-fitted check.
- [ ] Machine-readable report: dataset_version, split, audit_status, overlap counts,
      near_duplicate_warnings, temporal_validation (bp §6.3).
- [ ] Report generated from the actual audit, not hardcoded.

Files it touches:
- `packages/trustbioeval/src/trustbioeval/leakage/`, tests.

Blocked by: 05.