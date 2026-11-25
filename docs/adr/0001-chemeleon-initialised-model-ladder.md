# 1. CheMeleon-initialised model ladder

Status: accepted
Date: 2026-11-25

## Context

The blueprint's model competition (RF + LightGBM + Chemprop D-MPNN, bp §5.1) is sound but no
longer frontier. The research brief (brief §1) reports that on TDC ADMET, well-tuned
fingerprint/GBDT models and Chemprop trade wins per endpoint with tiny margins (Chemprop v2
beats CatBoost on DILI by +0.016 AUROC; per-endpoint family selection buys +0.004 overall),
and that CheMeleon — a D-MPNN pretrained on ~1M PubChem molecules to regress ~1,600 Mordred
descriptors, ~12.9M params — wins 75% of Polaris tasks vs RF 68%, fastprop 36%, Chemprop 32%,
and 97% on MoleculeACE. CheMeleon ships inside Chemprop under a permissive licence.

## Decision

Adopt the ladder `Ridge -> RF/Morgan -> LightGBM/RDKit -> GBDT on MapLight FP + GIN embeddings
-> Chemprop v2 -> Chemprop v2 initialised from CheMeleon weights -> per-endpoint best-of`,
plus a +217-RDKit-descriptor ablation arm. Selection is per endpoint, never global.

## Consequences

- The ladder top is reproducible only if pretrained-weight provenance and hash are recorded in
  the model card.
- Margins are small; the deliverable is the ladder and the selection rule, not a single winner.
- CheMeleon is a preprint (arXiv:2506.15792); peer-reviewed status is `[NEEDS VERIFICATION]`.
- Activity cliffs remain unresolved by CheMeleon and most tested models (brief §1).

## Alternatives considered

- Keep the blueprint's three-model competition: rejected, no longer frontier (brief §1).
- Single global winner across endpoints: rejected, per-endpoint selection dominates (brief §1).
- Tabular/in-context foundation models as the top rung: deferred; Chemprop was competitive but
  did not dominate on Polaris + MoleculeACE (brief §1, arXiv:2604.16123).

## Revisit when

A peer-reviewed head-to-head shows CheMeleon init no longer beats random-init Chemprop v2 on
the structural-frontier split, or a new pretrained backbone dominates Polaris + MoleculeACE.