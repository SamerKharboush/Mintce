# Five-way split engine

Status: ready-for-agent

Outcome: deterministic random, scaffold, cluster, temporal and structural-frontier splits
exist, each emitting a reproducible manifest.

Acceptance criteria:
- [ ] Random: identical standardised parents grouped; no cross-partition parent (bp §4.2).
- [ ] Scaffold: whole Bemis-Murcko groups per partition; acyclic explicit.
- [ ] Cluster: Butina on Morgan FP, configurable Tanimoto cutoff (start 0.6), sensitivity
      option (bp §4.2).
- [ ] Temporal: real chronology; publication-year proxy labelled retrospective.
- [ ] Structural-frontier: frontier split per spec §5.1 (brief §4).
- [ ] Nominal 80/10/10, grouping rules take precedence.
- [ ] Manifest: dataset_version, source_release, curation_version, standardisation_version,
      split_strategy, split_seed, algorithm, cutoff, train/val/test id hashes, created_at
      (bp §4.3).
- [ ] Same config + seed => identical manifest.

Files it touches:
- `packages/chemops/src/chemops/splitting.py`, `packages/benchmark_engine/src/.../splits/`,
  tests.

Blocked by: 04.