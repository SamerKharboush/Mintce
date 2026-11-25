# 4. Structural-frontier as a required split

Status: accepted
Date: 2026-11-25

## Context

The blueprint uses four splits (random/scaffold/cluster/temporal, bp §4.2). The brief (brief §4)
shows scaffold split is no longer a defensible hard split: a 2026 preprint shows TDC
Lipophilicity is a single-assay task a trivial lookup predictor solves (MAE 0.0069 on its own
scaffold fold), and a structural-frontier split inflates error by a taskwise median of 87.0%
over a scaffold control on six public ADMET tasks. TDC ADMET Group requires five seeded runs;
many public leaderboard entries do not meet that standard.

## Decision

Add a fifth split — structural-frontier — alongside random/scaffold/cluster/temporal. Evaluate
on Polaris single-lab sets in addition to TDC. Mandate five seeds everywhere. Add a
trivial-nearest-neighbour-lookup contamination probe: if a lookup matches the model, the
benchmark is broken, not the model.

## Consequences

- Every model is evaluated on five splits with five seeds; cost rises but trust is the product.
- The contamination probe is a release blocker.
- Polaris single-lab set licence/identifier is `[NEEDS VERIFICATION]`.

## Alternatives considered

- Keep four splits: rejected, scaffold split is solvable by trivial lookup (brief §4).
- Drop the trivial-lookup probe: rejected, it is the cheapest contamination detector.
- Single-seed evaluation: rejected, TDC standard is five seeds (brief §4).

## Revisit when

A structural-frontier split becomes standard practice with a reference implementation, or a
consensus hard-split protocol supersedes it.