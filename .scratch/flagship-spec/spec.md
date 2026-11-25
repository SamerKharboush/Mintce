# Frozen engineering specification — Molecular Intelligence & Discovery Platform

Status: frozen for sprint 1. Supersedes blueprint.md §17 where marked.
Every quantitative claim traces to `.scratch/flagship-spec/research-brief.md` (cited as
`brief §N`) or to `blueprint.md` (cited as `bp §N`). Unknown figures are `[NEEDS VERIFICATION]`
and are enumerated in `open-questions.md`.

## 1. Scope

v1 exists to support one decision: *given a library of up to 10,000 compounds and one
biological target, which compounds are worth experimental spend, why, and how confident are we?*

v1 does:
- Standardise, deduplicate and featurise a compound library (Engine 0, `chemops`).
- Predict four endpoints with calibrated uncertainty and a shift-aware abstention verdict
  (Engine A, ADMET Trust).
- Audit generalisation across five splits, with contamination probes, and publish a
  reproducible leaderboard (Engine B, Hard-Split Benchmark).
- Run a cost-tiered structure-aware cascade against one validated target structure and
  produce Pareto-ranked, evidence-traceable dossiers (Engine C, Structure-Aware Discovery).

v1 refuses to:
- Mix target variants or assay types into one label (AGENTS.md rule 1).
- Call a molecule safe or promising because a model scored it favourably (rule 2).
- Present a docking or co-folding score as a measured binding affinity (rule 3).
- Render an uncertain prediction as a confident recommendation; it abstains instead (rule 4).
- Claim higher raw per-endpoint accuracy than ADMET-AI (brief §5).
- Build generative chemistry, MD, FEP, quantum chemistry, clinical outcome prediction,
  synthesis planning, covalent docking, or every human kinase (bp §1.3).

## 2. Frozen decision table

Supersedes bp §17. "Supersedes?" = Yes only where the v1 choice differs from bp §17.

| Decision | v1 choice | Supersedes bp §17? | Why (traced) |
|---|---|---|---|
| Platform | Molecular Intelligence (monorepo) | No | bp §17 |
| Target | Human EGFR wild-type, reversible ATP-site | No | bp §1.1 |
| Target identifier | CHEMBL203 | No | bp §1.1 |
| Structure | PDB 1M17 initially, registry for more | No | bp §7.1 |
| Target endpoint | Biochemical IC50 / pIC50 | No | bp §1.1 |
| ADMET endpoints | Solubility, hERG, microsomal clearance | No | bp §17 |
| Target data | ChEMBL 37, primary assay CHEMBL5736995, replication CHEMBL3705421 | No | bp §3.1 |
| ADMET data | AqSolDB + TDC hERG + TDC Clearance_Microsome_AZ | No | bp §3.2 |
| External ADMET eval | OpenADMET ExpansionRx + Polaris single-lab sets | Yes (adds Polaris) | brief §4 |
| Classical ML | Ridge, RF/Morgan, LightGBM/RDKit | No | bp §5.1 |
| Deep learning | Chemprop v2, random init | Yes (v2) | brief §1 |
| Model ladder top | Chemprop v2 initialised from CheMeleon weights | Yes | brief §1 |
| Model selection | Per-endpoint best-of across families | Yes | brief §1 |
| Descriptor ablation | +217 RDKit descriptor arm | Yes (new) | brief §1 |
| Evaluation splits | Random, scaffold, cluster, temporal, **structural-frontier** | Yes (adds 5th) | brief §4 |
| Seeds | Five everywhere | Yes (was "five initial") | brief §4 |
| Contamination probe | Trivial nearest-neighbour lookup baseline | Yes (new) | brief §4 |
| Calibration (classification) | Temperature scaling | No | bp §5.5 |
| Regression uncertainty | Weighted conformal intervals | Yes (was "ensembles + conformal") | brief §2 |
| Abstention gate | Shift-aware weighted CP (KMM-CP / label-shift) | Yes | brief §2 |
| Plain split-conformal | Baseline arm only | Yes (demoted) | brief §2 |
| Docking | Cost-tiered cascade Vina -> GNINA -> Boltzina -> Boltz-2 | Yes | brief §3 |
| Deep-learning rescoring | GNINA CNN, tier 2 | No | bp §7.2 |
| Affinity tier | Boltzina on Vina poses, then full Boltz-2 | Yes (new) | brief §3 |
| Pose validation | PoseBusters + redocking RMSD < 2 A | No | bp §7.3 |
| Prioritisation | Multi-objective / Pareto | No | bp §7.5 |
| Uncertainty in API | Required field, never optional | Yes (new) | brief §2, AGENTS rule 4 |
| API | FastAPI | No | bp §8.1 |
| UI | Next.js | No | bp §8.1 |
| GPU | NVIDIA CUDA | No | bp §17 |
| Experiment mgmt | MLflow | No | bp §17 |
| Data reproducibility | DVC | No | bp §17 |
| Deployment | Docker | No | bp §17 |

## 3. Data contracts

Common invariants for every dataset:
- Raw records are immutable; curated tables are derived and versioned separately (bp §3.1).
- Every record carries `dataset_version`, `source_release`, `curation_version`,
  `standardisation_version`, `download_timestamp`, `checksum`.
- Licence recorded in `licenses/datasets.csv`; unknown licence is `[NEEDS VERIFICATION]` and
  blocks redistribution, not internal evaluation.
- Censored measurements (`<`, `>` modifiers) are never imputed as exact values.

### 3.1 EGFR potency (ChEMBL 37)
- Schema: `activity_id, molecule_chembl_id, parent_molecule_chembl_id, target_chembl_id,
  assay_chembl_id, document_chembl_id, standard_type, standard_relation, standard_value,
  standard_units, pchembl_value, assay_type, assay_description, target_organism,
  target_variant, assay_confidence, data_validity_comment, document_year, source_release`
  (bp §3.1).
- Provenance: ChEMBL release 37, target CHEMBL203, primary assay CHEMBL5736995.
- Licence: CC BY-SA 3.0 (bp §3.3); share-alike applies to redistribution.
- Censored handling: `standard_relation` in {`=`,`<`,`>`}; only `=` exact values enter the
  primary benchmark; `<`/`>` retained with censor flag for sensitivity analysis.
- Label: `pIC50 = 9 - log10(IC50_nM)`; original units preserved alongside.

### 3.2 Solubility (AqSolDB)
- Schema: `compound_id, smiles, standard_value, standard_units, source, is_censored`.
- Provenance: AqSolDB, 9,982 unique compounds (bp §3.2).
- Licence: CC0 (bp §3.2).
- Censored handling: flag and exclude from primary regression; sensitivity arm includes.
- Label: log solubility, evaluation unit stated explicitly (bp §6.1).

### 3.3 hERG (TDC)
- Schema: `compound_id, smiles, label, assay_id, source`.
- Provenance: TDC hERG, 648 observations (bp §2).
- Licence: `[NEEDS VERIFICATION]`.
- Censored handling: not applicable (binary); class imbalance reported, AUPRC mandatory.
- Small-n rule: uncertainty reported with explicit small-sample caveat (bp §2).

### 3.4 Clearance (TDC Clearance_Microsome_AZ)
- Schema: `compound_id, smiles, standard_value, standard_units, source`.
- Provenance: TDC, 1,102 observations (bp §2).
- Licence: `[NEEDS VERIFICATION]`.
- Censored handling: flag and exclude from primary; sensitivity arm includes.

### 3.5 External ADMET (OpenADMET ExpansionRx)
- Schema: ML-ready table + raw table preserving out-of-range modifiers.
- Provenance: OpenADMET ExpansionRx, 15,226 records, nine endpoints (bp §2, §3.2).
- Licence: CC BY 4.0 **as stated by bp §3.2, not independently confirmed** (open-questions item 3); attribution required. Status is `stated-unconfirmed`, which permits internal evaluation and redistribution under attribution, but the confirmation remains an open item rather than a settled fact.
- Censored handling: raw modifiers preserved; interval-censored sensitivity analysis;
  never silently dropped.
- Role: external generalisation only; never merged into training without documented
  endpoint/unit/overlap reconciliation (bp §3.2).

### 3.6 Polaris single-lab sets
- Schema: `compound_id, smiles, endpoint, value, unit, lab_provenance, protocol_ref`.
- Provenance: Polaris single-lab-provenance datasets incl. a single-lab Biogen ADME set
  (brief §4).
- Licence: `[NEEDS VERIFICATION]`. Set identifier for the Biogen ADME set:
  `[NEEDS VERIFICATION]`.
- Censored handling: per-source; default flag-and-exclude with sensitivity arm.
- Role: honest external evaluation alongside TDC (brief §4).

### 3.7 Standardisation pipeline invariants
`chemops` must satisfy, deterministically and version-pinned (bp §4.1):
1. Original submitted structure preserved; standardised parent stored separately.
2. Stereochemistry never silently removed.
3. Salt/fragment policy recorded with the retained fragment and reason.
4. Tautomer/charge policy explicit and versioned. **v1 pins `preserve`**: no tautomer
   enumeration, formal charge as submitted. Tautomer canonicalisation is version-sensitive
   and would change compound identity, which would silently break every split manifest; any
   change is a new policy version, never an in-place edit.
5. Stable compound id derived from versioned structure identity, not row number.
6. Same input + same policy version + **same software environment** => byte-identical
   output over the **canonical payload**. A split manifest carries `created_at`, so
   whole-file byte equality is impossible by construction; the canonical payload excludes
   the timestamp, `manifest_hash` is taken over it, and the reproducibility gate compares
   that. `created_at` is provenance held outside the compared bytes. The environment is part of the identity: RDKit changes canonical SMILES and
   fingerprint output between releases, so `environment.lock` is a determinism input, not
   just provenance (consistent with the traceability tuple in §10).
7. Preprocessing (scaler, imputer, featuriser) fitted on train only; test transform is
   inference-only.

## 4. Engine A — ADMET Trust

Endpoints: EGFR WT pIC50 (regression), solubility (regression), hERG (classification),
clearance (regression). Each endpoint has its own dataset, splits, calibration, model card.

### 4.1 Model ladder (per endpoint)

| Rank | Model | Representation | Role | Source |
|---|---|---|---|---|
| 0 | Mean / majority | none | floor | bp §5.1 |
| 1 | Ridge | descriptors + FP | linear baseline | bp §5.1 |
| 2 | Random Forest | Morgan FP | classical nonlinear | bp §5.1 |
| 3 | LightGBM | RDKit descriptors | tabular | bp §5.1 |
| 4 | GBDT | MapLight FP + GIN embeddings | frontier classical | brief §1 |
| 5 | Chemprop v2 | molecular graph | structure-aware | brief §1 |
| 6 | Chemprop v2 + CheMeleon init | molecular graph | frontier ladder top | brief §1 |
| 7 | Per-endpoint best-of | any | selection rule | brief §1 |
| A | +217 RDKit descriptor augmentation | descriptors | cheap ablation | brief §1 |

Selection is per endpoint, never global (brief §1: per-endpoint family selection buys
+0.004 overall; Chemprop v2 beats CatBoost on DILI by only +0.016 AUROC — margins are tiny,
so the ladder, not a single winner, is the deliverable).

### 4.2 Feature representations
- Morgan FP radius 2, 2,048 bits; count FP as ablation (bp §5.2).
- Physicochemical descriptors: MW, LogP, TPSA, HBD, HBA, rotatable bonds, ring count,
  fraction Csp3, formal charge, aromaticity features (bp §5.2).
- Molecular graph for Chemprop (bp §5.2).
- Structure-based features only after 2D models are established (bp §5.2).

### 4.3 Uncertainty stack
- Classification: temperature scaling on held-out calibration set; Brier, ECE; risk-coverage.
- Regression: ensemble disagreement + weighted conformal prediction intervals.
- Applicability domain: nearest-training-neighbour similarity + training-distribution check.
- Shift estimator: KMM (selective kernel mean matching) or label-shift marginal ratios,
  producing per-calibration-point weights `w` (brief §2).
- Baseline arm: plain split-conformal, reported for contrast only (brief §2).

### 4.4 Abstention policy (decision rule)

Per compound `c`, per axis `a`, with target coverage `1-α`:

- Classification: compute nonconformity score `s(c)`; weighted calibration quantile
  `q̂ = Quantile_{1-α}({s_i · w_i})`. Abstain if `s(c) > q̂` OR `AD(c) = out` OR
  `disagreement(c) > d*`.
- Regression: weighted conformal interval `[l(c), u(c)]`; abstain if `(u-l)/2 > w*` OR
  `AD(c) = out` OR `disagreement(c) > d*`.

`α, w*, d*` and the AD similarity cutoff `s*` are **calibration-time outputs**, chosen on
validation data to satisfy: shift-weighted empirical coverage `>= 1-α` AND risk-at-coverage
`<= target`. They are not constants invented by this spec. Calibration protocol is fixed;
the numeric values are produced by the calibration job and recorded in the model card.

Abstention is a first-class output (AGENTS rule 4), never an error and never a positive
ranking (bp §5.5).

## 5. Engine B — Hard-Split Benchmark

### 5.1 Five splits
| Split | Tests | Rule |
|---|---|---|
| Random | interpolation | group identical standardised parents; no cross-partition parent |
| Scaffold | new scaffolds | whole Bemis-Murcko groups; acyclic handled explicitly |
| Cluster | new families | Butina on Morgan FP, configurable Tanimoto cutoff (start 0.6) |
| Temporal | later data | real chronology; publication-year proxy labelled retrospective |
| Structural-frontier | unfamiliarity beyond scaffold id | frontier split per brief §4; inflates error (median +87.0% over scaffold control, six tasks) |

Nominal 80/10/10, grouping rules take precedence (bp §4.2).

### 5.2 Leakage audit (release blocker)
Automatic tests, all must pass (bp §11.3):
- exact parent overlap = 0; scaffold overlap = 0 in scaffold split; cluster overlap = 0 in
  cluster split; no future obs in temporal train; no test labels in selection/calibration;
  no duplicate measurements counted as independent; preprocessing train-fitted.
- **Trivial-lookup probe** (brief §4): a nearest-neighbour lookup predictor is run on each
  test fold. If it matches the model, the benchmark is broken, not the model. Reference
  result: TDC Lipophilicity trivial lookup MAE 0.0069 on its own scaffold fold.
- Near-duplicate pairs reported with threshold and both ids; never silently deleted
  (bp §6.3).

### 5.3 Leaderboard schema
Per endpoint x split x model: `endpoint, split, model, model_version, seed, metric, value,
ci_low, ci_high, n_train, n_test, applicability_domain_summary, abstention_coverage,
dataset_version, split_manifest_hash`. Rows ordered by generalisation, not one overall score
(bp §6.2). Every row references an immutable experiment and model version.

### 5.4 Statistical protocol
- Five seeds everywhere (brief §4).
- Aggregate = mean +/- std over seeds; per-seed predictions retained.
- Bootstrap CIs with grouped resampling where observations are correlated (bp §6.1).
- Comparisons that get CIs: any two models on the same split; random-vs-scaffold
  degradation; structural-frontier-vs-scaffold gap; with/without docking; with/without
  abstention. A difference is claimed only if CIs do not overlap.

## 6. Engine C — Structure-Aware Discovery

### 6.1 Four-tier cascade (10,000-compound worked budget)

| Tier | Method | In | Out | Wall-clock | GPU-hours |
|---|---|---|---|---|---|
| 0 | Vina docking | 10,000 | 10,000 | `[NEEDS VERIFICATION]` | 0 (CPU) |
| 1 | GNINA CNN rescore | 10,000 | ~1,000 | `[NEEDS VERIFICATION]` | `[NEEDS VERIFICATION]` |
| 2 | Boltzina on Vina poses | ~1,000 | ~300 | derived ~1,695 s | ~0.47 (derived) |
| 3 | Full Boltz-2 co-folding + affinity | ~300 | ~50 | derived ~6,000 s | ~1.67 (derived) |
| — | Total cascade | 10,000 | ~50 | — | ~2.14 + tier-1 `[NEEDS VERIFICATION]` |
| — | Full Boltz-2 on all 10,000 (rejected) | 10,000 | 10,000 | — | ~55.6 |

Derivation: brief §3 gives Boltz-2 at ~20 s/compound/GPU (~55 GPU-hours per 10,000) and
Boltzina up to 11.8x faster. **Each tier's cost is computed on the compounds entering it, not
on the survivors** — tier 2 pays for ~1,000 Boltzina runs (1,000 x 20/11.8 s) and tier 3 for
~300 Boltz-2 runs (300 x 20 s). Tier-2/3 GPU-hours are arithmetic on those two figures, not
independent measurements; the 11.8x is an upper bound ("up to"), so tier 2 is a floor. The
cascade's justification survives this correction: ~2.14 GPU-hours versus ~55.6 for full Boltz-2
on all 10,000, a ~26x reduction. Retention rates (~1,000,
~300, ~50) are tunable config, not scientific thresholds (bp §7.4). Tier-1 GPU cost is
`[NEEDS VERIFICATION]`.

### 6.2 Pose validation
- Redocking of 1M17 native ligand; symmetry-corrected heavy-atom RMSD < 2 A acceptance
  (bp §7.3).
- PoseBusters geometry/clash/chemical-validity check on every retained pose (bp §7.2).
- Known-inhibitor positive controls and nonbinder decoys; EF1% / BEDROC where a reference
  set exists (bp §7.3).
- A low docking score is never reported as binding affinity (AGENTS rule 3).

### 6.3 Multi-objective Pareto prioritisation
Dimensions: predicted EGFR potency, solubility, hERG liability, clearance, uncertainty,
applicability domain, docking plausibility, SA score (bp §7.5). No weighted sum. Explicit
configurable safety constraints; uncertain candidates routed to a review queue, never to a
positive ranking (bp §7.4-7.5).

## 7. Engine interaction rules (machine-checkable predicates)

Let for compound `c`: axis verdicts `A_admet(c)`, `A_target(c)`, `A_struct(c)` each in
{`pass`,`caution`,`abstain`,`fail`}; overall `V(c)`; docking field `dock(c)`; label key
`K(c) = (target_variant, assay_type)`.

- **P1 (no masking).** `V(c) = meet(A_admet, A_target, A_struct)` in the safety lattice
  `fail < abstain < caution < pass`. A favourable `A_target` or `A_struct` cannot raise
  `V(c)` above `A_admet(c)`. Violation => test fails.
- **P2 (abstention propagates).** If any axis `(c) = abstain` then `V(c) ∈ {abstain, review}`
  and `V(c) != pass`. (AGENTS rule 4.)
- **P3 (label purity).** Prediction functions are keyed by `K(c)`; any record whose
  `target_variant` or `assay_type` is null/ambiguous cannot enter a leaderboard row.
  (AGENTS rule 1.)
- **P4 (score typing).** The response field is `docking_score` (or `cofolding_score`); a
  schema that maps it to `binding_affinity` fails validation. (AGENTS rule 3.)
- **P5 (no safety claim).** No field `safe` or `promising` may be set true from a model
  score alone; it requires `experimental_evidence = true`. (AGENTS rule 2.)

These predicates are asserted in unit tests over synthetic compounds and in the end-to-end
screening report.

## 8. System architecture

Adopt bp §8 stack unchanged: FastAPI, Pydantic, Next.js, PostgreSQL, Celery+Redis, S3/MinIO,
MLflow, DVC, RDKit/PyTorch/Chemprop, Vina+GNINA, Docker Compose, GitHub Actions.

Additions forced by (a)-(d), each named with justification:
- **A1 CheMeleon weight artifact + registry entry** (brief §1): model card records
  pretrained-weight provenance and hash; ladder top is reproducible.
- **A2 Shift estimator service in `trustbioeval`** (brief §2): KMM / label-shift weights,
  calibration-set store; abstention gate needs it.
- **A3 Docking budget config + per-tier retention rates** (brief §3): cascade is tunable,
  GPU-hour budget is a config, not code.
- **A4 Boltz-2 / Boltzina GPU worker** (brief §3): tier 3-4 need a CUDA worker distinct
  from the docking CPU worker.
- **A5 Structural-frontier split + Polaris loader + contamination probe** in
  `benchmark_engine` (brief §4): fifth split and honest external sets.

Runtime diagram:

```
WEB (Next.js)
   |
FASTAPI
   |-- PostgreSQL (metadata, jobs, predictions)
   |-- Redis (broker) --> CELERY WORKERS
   |                      |-- CPU: RDKit, LightGBM, Vina, DVC
   |                      |-- GPU: Chemprop, GNINA, Boltzina, Boltz-2
   |                      '-- Docking: Vina, PoseBusters
   |-- Object storage (files, models, reports)
   |-- MLflow <--> DVC
```

Job state machine (bp §8.5): `QUEUED -> VALIDATING -> STANDARDIZING -> PREDICTING ->
EVALUATING_RELIABILITY -> SELECTING_DOCKING_CANDIDATES -> DOCKING -> POSE_VALIDATION ->
RANKING -> COMPLETED`. Terminals: `COMPLETED_WITH_WARNINGS`, `FAILED`, `CANCELLED`. Every
job restartable from checkpoint; duplicate submission is idempotent.

## 9. API surface

Versioned REST (bp §8.3). Prediction responses carry `uncertainty` and `abstention` as
**required** fields.

| Method | Endpoint | Notes |
|---|---|---|
| POST | /api/v1/libraries | upload |
| GET | /api/v1/libraries/{id} | info |
| POST | /api/v1/screenings | returns job id, never blocks |
| GET | /api/v1/jobs/{id} | state |
| GET | /api/v1/screenings/{id}/results | compound results |
| GET | /api/v1/compounds/{id} | identity |
| GET | /api/v1/compounds/{id}/dossier | full evidence |
| POST | /api/v1/predictions/admet | required `uncertainty`, `abstention` |
| POST | /api/v1/predictions/egfr | required `uncertainty`, `abstention` |
| POST | /api/v1/docking/jobs | validated workflow |
| POST | /api/v1/benchmarks | launch |
| GET | /api/v1/benchmarks/{id} | results |
| GET | /api/v1/benchmarks/{id}/leaderboard | leaderboard |
| GET | /api/v1/models | list |
| GET | /api/v1/model-cards/{id} | docs |
| GET | /health/live, /health/ready | probes |

Prediction response shape (abridged):

```json
{
  "compound_id": "cmp_0001",
  "endpoint": "herg",
  "prediction": 0.18,
  "uncertainty": {"method": "weighted_conformal", "interval": [0.05, 0.31], "coverage": 0.9},
  "abstention": {"verdict": "abstain", "reasons": ["shift_weight_high"]},
  "applicability_domain": {"status": "moderate", "similarity": 0.42},
  "model_version": "herg-chemeleon-v1",
  "dataset_version": "tdc-herg-v1"
}
```

`abstention.verdict` is one of `predict | caution | abstain | invalid`; it is never omitted
 and never an HTTP error.

## 10. Acceptance criteria (each a failing test before code exists)

Chemistry (bp §11.1): valid SMILES parses; invalid SMILES raises; standardisation
deterministic under same policy; salt parent correct; stereo preserved; FP dims deterministic;
scaffold reproducible; no undocumented missing descriptors; duplicate parents detected.

Evaluation (bp §11.2): AUROC/AUPRC/Brier/ECE match fixtures; bootstrap CIs reproduce under
fixed seeds; classification threshold chosen without test labels; regression intervals have
documented empirical coverage; risk-coverage monotonic; invalid probs handled.

Leakage (bp §11.3, brief §4): all overlap counts 0; split manifest reproducible; trivial-
lookup probe runs and its MAE is reported per fold.

Calibration/abstention (brief §2): shift-weighted coverage `>= 1-α` on shift-weighted
validation; plain split-conformal reported as baseline and shown mis-calibrated under shift;
abstention verdict present in 100% of prediction responses.

Docking (bp §11.4, brief §3): protein identity/mutation validated; redocking RMSD < 2 A;
pose geometry validated; controls consistent; docking never labelled affinity; cascade
retention and GPU-hours logged per tier.

Interaction (spec §7): P1-P5 asserted over synthetic compounds; no favourable axis masks a
`fail`; abstention propagates; `docking_score` never mapped to affinity.

End-to-end (bp §11.6): 10,000 inputs processed without timeout/lost job/OOM; every output
traceable to `screening_id, dataset_version, curation_version, split_protocol, model_version,
model_hash, protein_structure_version, docking_protocol_version, software_environment,
timestamp`.

## 11. Explicit non-goals and known risks

Non-goals: see §1. Research gaps from brief §3-§5:
- No 2026 head-to-head of Boltz-2 vs Vina vs GNINA on a common VS set exists; this project
  may fill it, but cannot cite a winner.
- Could not confirm any Polaris "antidote" ADMET leaderboard exists.
- Deep-PK: no data found in search; capabilities `[NEEDS VERIFICATION]`.

Risks:
- CheMeleon is a preprint (arXiv:2506.15792); peer-reviewed status `[NEEDS VERIFICATION]`.
- KMM-CP coverage-gap reduction is a preprint claim (>50%, brief §2), not independently
  reproduced here.
- Structural-frontier error inflation (median +87.0%) is a single 2026 preprint on six tasks.
- Boltzina evaluated on 8 MF-PCBA assays only; mean AP 0.056 vs Boltz-2 0.084 (brief §3).
- hERG n=648: small-sample uncertainty dominates; AUPRC mandatory.
- Activity cliffs unresolved by CheMeleon and most tested models (brief §1).
- Docking scores are prioritisation aids, not affinities (AGENTS rule 3).