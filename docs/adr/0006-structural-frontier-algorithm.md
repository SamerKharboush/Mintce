# 6. Structural-frontier split — concrete algorithm

Status: accepted
Date: 2026-11-25

## Context

ADR 0004 requires a structural-frontier split but the source preprint (arXiv:2604.26498)
cites **no reference implementation**. `open-questions.md` item 10 records this gap. We must
implement the published *definition* without inventing a false provenance.

Definition (brief §4): a Bemis-Murcko scaffold id is only one notion of unfamiliarity; the
frontier split partitions on a stronger notion of structural distance from the training set
than scaffold identity.

## Decision

Implement the frontier split as a **greedy interior-growing train set** under an explicit,
named, configurable distance metric:

1. Distance metric is a named strategy in `DISTANCE_STRATEGIES` (default
   `tanimoto_morgan`: 1 - Tanimoto on Morgan FP radius 2, 2048 bits). Not a buried heuristic.
2. Seed train with the compound closest to the fingerprint centroid (ties broken by seed).
3. Repeatedly absorb into train the remaining compound with the **lowest** minimum distance
   to train (most "covered" / most similar to the interior). The dense interior fills train.
4. The leftover ~20% is the frontier; sort by minimum distance to train descending and assign
   the most distant to test, the next to validation.

This is **our interpretation of a published definition, not a port of the authors' code.** The
+87.0% median error-inflation figure is the authors' result, not a target we assert or
reproduce; it is not hardcoded as an expected value anywhere.

## Consequences

- Test compounds are, by construction, the most distant from train under the chosen metric —
  a strictly stronger unfamiliarity notion than scaffold identity (captures decoration and
  substituent differences that share a scaffold).
- The greedy is O(n^2) in the pairwise distance matrix; fine for n up to ~10^4 (the v1
  ceiling). A scalable nearest-neighbour approximation is a future option.
- New distance strategies can be added by registering a callable, with no change to the split.

## Alternatives considered

- Scaffold-only frontier: rejected, that is the scaffold split.
- Random frontier seed selection: rejected, non-reproducible without a fixed seed.
- Porting the preprint's method: impossible, no reference implementation is cited.

## Revisit when

A reference implementation or consensus definition of the structural-frontier split appears,
or the distance notion is shown to matter for the leaderboard (sensitivity study).