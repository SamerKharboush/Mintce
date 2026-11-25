# Evaluation metrics library

Status: ready-for-agent

Outcome: `trustbioeval` computes the metric suite against known fixtures, so every later number
is trustworthy.

Acceptance criteria:
- [ ] AUROC, AUPRC (convention explicit), MAE, RMSE, Spearman, R², MCC (bp §6.1).
- [ ] Brier score, ECE behave correctly on known calibrated and miscalibrated inputs
      (bp §11.2).
- [ ] Bootstrap CIs with grouped resampling; reproduce under fixed seeds (bp §6.1, §11.2).
- [ ] Risk-coverage curves monotonic in coverage by construction (bp §11.2).
- [ ] Invalid probabilities and missing labels handled explicitly.

Files it touches:
- `packages/trustbioeval/src/trustbioeval/metrics/`, `statistics/`, `risk_coverage/`, tests.

Blocked by: 01.