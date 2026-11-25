# Open questions

Every `[NEEDS VERIFICATION]` emitted in the spec, every search gap from the research brief, and
every decision made without sufficient evidence. For each: what is unknown, why it matters, the
cheapest way to resolve it. Each item in the first list corresponds to one `[NEEDS VERIFICATION]`
token emitted in `spec.md`.

## `[NEEDS VERIFICATION]` tokens emitted

1. **TDC hERG licence** — unknown. Matters: redistribution of hERG data. Resolve: read the TDC
   hERG dataset page licence field; record in `licenses/datasets.csv`.
2. **TDC Clearance_Microsome_AZ licence** — unknown. Matters: redistribution. Resolve: same as
   above.
3. **OpenADMET ExpansionRx licence** — recorded as CC BY 4.0 (bp §3.2) but not independently
   confirmed here. Matters: attribution obligations. Resolve: confirm on the dataset card.
4. **Polaris single-lab set licence** — unknown. Matters: redistribution. Resolve: check
   polaris-lib dataset card.
5. **Polaris Biogen ADME set identifier** — unknown. Matters: cannot freeze the external set.
   Resolve: locate the exact Polaris dataset id.
6. **Boltz-2 / GNINA / Boltzina licence and weight provenance** — unknown. Matters: model
   registry and redistribution. Resolve: read each model's licence.
7. **Tier-1 (GNINA CNN rescore) wall-clock and GPU-hours** — unknown. Matters: cascade budget
   completeness. Resolve: benchmark GNINA on the GPU workstation once, record per-tier.
8. **CheMeleon peer-reviewed status** — brief notes a secondary source claims a JCIM version;
   unverified. Matters: confidence level of the ladder top. Resolve: check the JCIM record.
9. **Deep-PK capabilities** — no data found in search (brief §5). Matters: comparison
   completeness. Resolve: fetch Deep-PK docs; until then all cells `Unknown`.
10. **Structural-frontier reference implementation** — brief names the split but no code. Matters:
    reproducibility. Resolve: locate the paper's code or reimplement from the definition.

## Search gaps from the research brief

- **No 2026 head-to-head of Boltz-2 vs Vina vs GNINA on a common VS set** (brief §3). Matters:
  the cascade ordering is reasoned, not measured head-to-head. Resolve: run it as a project
  experiment (publishable); until then retention rates are tunable, not validated.
- **No confirmed Polaris "antidote" ADMET leaderboard** (brief §4). Matters: cannot cite an
  external leaderboard. Resolve: none needed; we build our own.
- **CheMeleon secondary claim (9 of top 20 OpenADMET entries)** — low confidence, dates
  inconsistent (brief §1). Matters: not used in any claim. Resolve: ignore unless confirmed.

## Decisions made without sufficient evidence

- **Retention rates (~1,000 / ~300 / ~50)** — engineering starting points (bp §7.4), not
  scientific thresholds. Matters: cascade composition. Resolve: tune per compute budget; log
  per-tier retention and GPU-hours.
- **Butina Tanimoto cutoff 0.6** — blueprint's example; sensitivity to alternatives untested.
  Resolve: sweep cutoffs, report sensitivity.
- **80/10/10 nominal allocation** — blueprint default; grouping rules override. Resolve: none;
  documented convention.
- **Abstention thresholds `α, w*, d*, s*`** — deliberately not specified as constants; they are
  calibration-time outputs (spec §4.4). Matters: cannot hardcode. Resolve: calibration job emits
  them; recorded in model card.
- **Boltzina/Boltz-2 tier GPU-hours** — arithmetic on brief figures (20 s/compound, 11.8x upper
  bound), not measurements. Matters: budget is approximate. Resolve: measure on the GPU worker.
- **Docking tier-0/1 wall-clock** — `[NEEDS VERIFICATION]`; depends on hardware. Resolve:
  benchmark once on the target workstation.