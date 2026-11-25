# 3. Cost-tiered docking cascade

Status: accepted
Date: 2026-11-25

## Context

The blueprint uses a flat `Vina -> GNINA` (bp §17). The brief (brief §3) shows the field has
moved: GNINA > Vina on binding-affinity accuracy across all targets examined except CDK2;
Boltzina (Boltz-2's affinity module on Vina poses) reaches mean AP 0.056 vs Boltz-2 0.084 on 8
MF-PCBA assays, up to 11.8x faster; full Boltz-2 costs ~20 s/compound/GPU (~55 GPU-hours per
10,000), infeasible as a first-pass filter but viable as a re-scoring tier. No 2026 head-to-head
of Boltz-2 vs Vina vs GNINA on a common VS set exists.

## Decision

Replace the flat cascade with `Vina (10,000) -> GNINA CNN rescore (~1,000) -> Boltzina on Vina
poses (~300) -> full Boltz-2 co-folding + affinity (~50)`. Per-tier retention rates are tunable
config; a GPU-hour budget is derived from the ~20 s/compound/GPU figure.

## Consequences

- Total cascade GPU-hours ~0.42 + tier-1 `[NEEDS VERIFICATION]`, vs ~55.6 for full Boltz-2.
- Tier-2/3 GPU-hours are arithmetic on brief figures (11.8x is an upper bound), not
  independent measurements.
- Boltzina evidence is 8 assays only; target-dependent.
- Fills a publishable gap (the missing head-to-head) but cannot cite a winner.

## Alternatives considered

- Keep flat Vina -> GNINA: rejected, one generation behind (brief §3).
- Full Boltz-2 on all 10,000: rejected, ~55 GPU-hours, infeasible as first pass (brief §3).
- GNINA-only rescoring: rejected, Boltzina/Boltz-2 add affinity signal on Vina poses.

## Revisit when

A common-set 2026 head-to-head appears, Boltz-2 per-compound cost drops materially, or
Boltzina mean AP approaches Boltz-2 on a broader assay panel.