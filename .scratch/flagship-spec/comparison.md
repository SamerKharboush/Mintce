# Competitive comparison

Source of every alternative's documented limitation: `research-brief.md` §5. `Unknown` is used
wherever the brief provides no evidence; no capability is asserted for an alternative without
a source. This platform's column is `design` (commitment), not a measured result.

## Capability matrix

| Tool | Calibrated uncertainty | Shift-aware calibration | Abstention policy | Applicability domain | Multi-split generalisation audit | Structural-frontier split | Contamination probes | Structure awareness | Cost-tiered scaling | Reproducibility / data versioning | Decision traceability | Open data + code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| This platform | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| ADMET-AI | No | No | No | No | No | No | No | No | No | Partial | No | Yes |
| SwissADME | No | No | No | No | No | No | No | No | No | Unknown | No | Unknown |
| pkCSM | No | No | No | No | No | No | No | No | No | Unknown | No | Unknown |
| admetSAR | No | No | No | No | No | No | No | No | No | Unknown | No | Unknown |
| Deep-PK | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown | Unknown |
| Vina / GNINA alone | No | No | No | No | No | No | No | Yes | No | Partial | No | Yes |
| Boltz-2 alone | No | No | No | No | No | No | No | Yes | No | Partial | No | Yes |

Documented limitations behind each `No`/`Partial` (brief §5):
- ADMET-AI: no UQ, no abstention, no applicability domain, scaffold-split evaluation only, no
  structure/target awareness. `Partial` reproducibility = open source, but no data versioning
  claim in brief.
- SwissADME: rule-based/limited ML, no UQ, no target awareness, does not predict pKa.
- pkCSM: "lower predictive ability than SwissADME" per comparison study; no UQ.
- admetSAR: no UQ, older models, no structure awareness.
- Deep-PK: no data found in this search — all `Unknown`.
- Vina / GNINA alone: no ADMET, no calibration, scores routinely misread as affinities.
- Boltz-2 alone: ~20 s/compound/GPU; no ADMET; no abstention; infeasible at 10k unaided.
- General review (brief §5): "the majority of currently proposed tools do not consider a
  proper set of ADMET endpoints nor open their used experimental data."

## What we do NOT claim

Raw per-endpoint accuracy parity with ADMET-AI is the **target**, not superiority. We do not
claim this platform beats ADMET-AI on any per-endpoint accuracy metric. ADMET-AI ranks highest
on average on the TDC ADMET leaderboard and is the fastest web predictor (brief §5); we do not
contest that. The differentiating axis is **decision quality under distribution shift**:
calibrated, shift-aware uncertainty with a tuned abstention policy, multi-split generalisation
auditing including the structural-frontier split with contamination probes, and a cost-tiered
structure-aware cascade, under one reproducible, decision-traceable artifact (brief §5). That
combination is the only positioning claim this project asserts.

## How we prove it

Each claimed advantage is paired with the experiment that would falsify it and the metric that
settles it. A claim is withdrawn if its falsifier fires.

| Claimed advantage | Falsifying experiment | Settling metric |
|---|---|---|
| Shift-aware calibration beats plain split-conformal under shift | Calibrate both on ChEMBL/TDC, deploy on a vendor-like shifted set; compare | Coverage gap under shift; shift-weighted empirical coverage vs `1-α` |
| Abstention improves decision quality | With vs without abstention, evaluated on an independent assay set | Risk-coverage AUC; risk at fixed coverage |
| Structural-frontier split is a harder, honest test | Scaffold vs structural-frontier on the same models/seeds | Error inflation (median), reported with CIs; five seeds |
| Contamination probe catches broken benchmarks | Run trivial nearest-neighbour lookup on each fold | Lookup MAE vs model MAE per fold (reference: TDC Lipophilicity 0.0069) |
| Cost-tiered cascade preserves early enrichment per GPU-hour | Vina-only vs full cascade vs full Boltz-2 at equal budget | Early enrichment per GPU-hour; mean AP (Boltz-2 0.084, Boltzina 0.056 on 8 MF-PCBA assays) |
| Structure-aware evidence improves prioritisation on novel chemistry | ADMET-only vs +EGFR vs +docking, with/without abstention, on a genuinely independent reference | External enrichment with CIs; improvement claimed only if CIs separate |
| Per-endpoint best-of beats a single global model | Global winner vs per-endpoint selection across the ladder | Per-endpoint metric deltas with CIs (margins are tiny: +0.004 overall, +0.016 AUROC DILI) |
| Decision traceability holds end to end | Rebuild a screening report from the traceability tuple alone | Byte-reproducible report; all provenance fields present |