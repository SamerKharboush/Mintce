# Phase-1 reproducibility gate: rebuild from manifests

Status: ready-for-agent

Outcome: a fresh environment can rebuild the curated dataset, splits, and leakage report from
the documented source and config — the Phase 1 gate.

Acceptance criteria:
- [ ] One documented command rebuilds curation + splits + audit from frozen config.
- [ ] Rebuilt split manifest is byte-identical to the committed one.
- [ ] Rebuilt leakage report matches (overlap counts 0, probe MAE reproduced).
- [ ] Environment lock captures all dependency versions.
- [ ] A README section states the exact reproduction steps.

Files it touches:
- `dvc.yaml`, `params.yaml`, `packages/benchmark_engine/`, `docs/`, `README.md`.

Blocked by: 05, 07, 08, 09, 10.