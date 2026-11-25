# Phase-1 reproducibility gate: rebuild from manifests

Status: ready-for-agent

Outcome: a fresh environment can rebuild the curated dataset, splits, and leakage report from
the documented source and config — the Phase 1 gate.

Acceptance criteria:
- [ ] One documented command rebuilds curation + splits + audit from frozen config.
- [x] Rebuilt split manifest's **canonical payload** (excluding `created_at`) is byte-identical and hash-equal to the committed one. Whole-file equality is impossible because the manifest carries a timestamp; the timestamp is provenance outside the compared payload.
- [ ] Rebuilt leakage report matches (overlap counts 0, probe MAE reproduced).
- [ ] Environment lock captures all dependency versions.
- [ ] A README section states the exact reproduction steps.

Files it touches:
- `dvc.yaml`, `params.yaml`, `packages/benchmark_engine/`, `docs/`, `README.md`.

Blocked by: 05, 07, 08, 09, 10.