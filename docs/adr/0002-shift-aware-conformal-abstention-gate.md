# 2. Shift-aware conformal as the abstention gate

Status: accepted
Date: 2026-11-25

## Context

Standard conformal prediction assumes exchangeable calibration/test data, "rarely realistic in
practice" (brief §2, KMM-CP arXiv:2603.26415). A screening cascade is by construction a
covariate-shift problem: calibrate on ChEMBL/TDC, deploy on a vendor library. Plain
split-conformal is therefore provably mis-calibrated in exactly the regime the product operates
in. KMM-CP reports >50% reduction in coverage gap on molecular benchmarks under realistic
shift; label-shift CP reweights conformal scores by marginal label probability ratios without
retraining. A 2026 survey notes CP gives finite-sample coverage only under exchangeability, and
MUBen shows not every UQ method improves performance — UQ must be benchmarked, not assumed.

## Decision

Use shift-aware weighted conformal prediction (KMM-CP / label-shift reweighting) as the
production abstention gate. Keep plain split-conformal only as a baseline arm reported for
contrast. Thresholds (`α, w*, d*, s*`) are calibration-time outputs, not constants.

## Consequences

- The strongest novelty claim rests on this gate; it must be benchmarked against the baseline
  and shown mis-calibrated under shift.
- Requires a shift estimator (KMM / label-shift weights) and a calibration-set store.
- Coverage guarantees are only as good as the shift model; residual shift is a known risk.

## Alternatives considered

- Plain split-conformal as production: rejected, mis-calibrated under shift (brief §2).
- Ensemble disagreement alone: rejected as sole gate; UQ choice must be benchmarked (MUBen).
- Temperature scaling for regression: rejected, appropriate only for classification (bp §5.5).

## Revisit when

A peer-reviewed result shows KMM-CP does not reduce coverage gap on our shifts, or a cheaper
shift estimator matches it, or exchangeability is demonstrated for a target deployment.