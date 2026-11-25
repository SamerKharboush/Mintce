# Glossary

Domain vocabulary for the Molecular Intelligence & Discovery Platform. Use these terms exactly;
do not drift to the synonyms in "terms we deliberately avoid".

- **Applicability domain** — the region of chemical space in which a model's predictions are
  supported by its training data, assessed by similarity and training-distribution checks.
- **Abstention** — a first-class output verdict meaning the system declines to rank or
  recommend a compound because its prediction is too uncertain; not an error state.
- **Calibration** — agreement between predicted probabilities (or intervals) and observed
  frequencies; measured by Brier score, ECE, and empirical coverage.
- **Coverage gap** — the difference between nominal and empirical coverage of a prediction
  interval, typically measured under distribution shift.
- **Conformal prediction** — a distribution-free method producing prediction sets/intervals
  with finite-sample coverage guarantees that hold only under exchangeability.
- **Covariate shift** — a change in the input (chemical) distribution between calibration and
  deployment, the regime a screening cascade operates in by construction.
- **Structural frontier** — a split that holds out molecules unfamiliar beyond a single
  scaffold-id notion, inflating error relative to a scaffold control.
- **Scaffold split** — a split assigning whole Bemis-Murcko scaffold groups to one partition.
- **Cluster split** — a split assigning Butina clusters (Morgan-fingerprint similarity) to one
  partition.
- **Temporal split** — a split training on earlier experimental/publication time and testing on
  later; a publication-year proxy is labelled retrospective, not prospective.
- **Early enrichment** — the concentration of active compounds near the top of a ranked list;
  reported per GPU-hour for cascade comparisons.
- **Risk-coverage curve** — a curve of error (risk) as the fraction of abstained compounds
  (coverage) varies; summarizes selective-prediction quality.
- **Pose validity** — whether a generated ligand pose passes geometric, steric and chemical
  plausibility checks (PoseBusters) and redocking RMSD criteria.
- **Synthetic accessibility** — a heuristic estimate of how hard a compound is to synthesise;
  not a synthesis route or proof of manufacturability.
- **Pareto front** — the set of non-dominated compounds across multiple objectives; no single
  weighted-sum score.
- **Decision trace** — the complete, reproducible record (data, split, model, structure,
  protocol, environment versions) behind a prioritisation or prediction.
- **Endpoint** — a single, explicitly defined measured property (e.g. solubility, hERG, pIC50)
  with its own dataset, label definition and task type.
- **Assay type** — the experimental measurement category (e.g. biochemical IC50, cell-based
  activity); different assay types are never merged into one label.
- **Censored measurement** — a value reported only as below/above a detection limit (`<`, `>`);
  preserved with a censor flag, never imputed as exact.

## Terms we deliberately avoid

- **"accuracy"** unqualified — always name the metric (AUROC, AUPRC, MAE, Spearman, Brier, ECE).
- **"binding affinity"** for a docking or co-folding score — say `docking_score` /
  `cofolding_score`; affinity is experimental.
- **"safe"** or **"promising"** as a model-derived verdict — requires experimental evidence.
- **"validated"** without a named protocol and acceptance criterion.
- **"state of the art"** without a cited source and confidence level.