# Phased implementation plan

Ordering rationale (read first): **Phase 1 delivers the evaluation harness and the leakage
audit before any model training.** The benchmark is what makes every later number
trustworthy. A model trained before the splits, the contamination probe and the statistical
protocol exist cannot be believed: a favourable score on a leaky or trivial-lookup-solvable
split is not evidence. This inverts the usual "train first, evaluate later" habit on purpose
(bp §16, brief §4).

Effort bands are rough relative sizes: S (days), M (1-2 weeks), L (3-6 weeks).

## Phase 1 — Evaluation harness and leakage audit (gate for everything)
- Objective: a trustworthy measurement substrate exists before any model.
- Deliverables: `chemops` standardisation + fingerprints + descriptors + scaffolds +
  deterministic splitting; `trustbioeval` metrics (AUROC, AUPRC, MAE, RMSE, Spearman, Brier,
  ECE, bootstrap CI, risk-coverage); five splits incl. structural-frontier; leakage audit
  suite; trivial-nearest-neighbour contamination probe; split manifests; dataset/model card
  templates; benchmark leaderboard schema; CI.
- Gate: all leakage overlap counts 0 on fixtures; trivial-lookup probe runs and reports MAE
  per fold; metrics reproduce known fixtures under fixed seeds; a fresh environment rebuilds
  a split manifest identically.
- Scientific risk retired: "our numbers are real" — kills leakage and trivial-solvability
  before they contaminate every later claim (brief §4).
- Effort: L.

## Phase 2 — Data contracts and frozen datasets
- Objective: immutable, versioned, licence-tracked inputs.
- Deliverables: dataset catalog + manifests for ChEMBL 37 EGFR, AqSolDB, TDC hERG, TDC
  clearance, ExpansionRx, Polaris single-lab sets; censored-measurement handling; raw vs
  curated separation; `licenses/datasets.csv`.
- Gate: every dataset has a manifest with checksum, version, licence slot; censored records
  flagged, never imputed; `[NEEDS VERIFICATION]` licences recorded and blocking only
  redistribution.
- Risk retired: silent data corruption / licence contamination.
- Effort: M.

## Phase 3 — Baseline model ladder (classical + Chemprop random init)
- Objective: honest floor and the non-frontier rungs of the ladder.
- Deliverables: Ridge, RF/Morgan, LightGBM/RDKit, GBDT on MapLight FP + GIN embeddings,
  Chemprop v2 random init; per-endpoint, five seeds, five splits; model cards.
- Gate: every model has measured metrics on all five splits with CIs; no model selected on
  random split alone; preprocessing train-fitted (audited).
- Risk retired: "the GNN is the winner" assumption (bp §5.1, brief §1).
- Effort: L.

## Phase 4 — CheMeleon-initialised ladder top + per-endpoint selection
- Objective: reach the frontier rung and the selection rule.
- Deliverables: Chemprop v2 initialised from CheMeleon weights; +217 RDKit descriptor
  ablation; per-endpoint best-of across families; weight provenance + hash in model card.
- Gate: ladder-top model card records pretrained-weight provenance; per-endpoint selection
  reproducible from frozen validation; no global winner imposed.
- Risk retired: "one model for all endpoints" and untraceable pretraining.
- Effort: M.

## Phase 5 — Shift-aware uncertainty and abstention gate
- Objective: the production abstention gate.
- Deliverables: temperature scaling; weighted conformal (KMM-CP / label-shift); plain
  split-conformal baseline arm; applicability domain; risk-coverage; calibration job that
  emits `α, w*, d*, s*`; abstention as first-class API field.
- Gate: shift-weighted coverage `>= 1-α` on shift-weighted validation; baseline shown
  mis-calibrated under shift; abstention present in 100% of responses; thresholds are
  calibration outputs, not constants.
- Risk retired: confident recommendations from mis-calibrated models (brief §2, AGENTS 4).
- Effort: L.

## Phase 6 — Structure engine, tiers 0-2 (Vina, GNINA, pose validation)
- Objective: validated docking protocol and cheap tiers.
- Deliverables: EGFR structure registry; 1M17 prep; redocking RMSD < 2 A; PoseBusters;
  Vina tier; GNINA CNN rescore tier; per-tier retention + GPU-hour logging.
- Gate: redocking and pose validation pass; controls consistent; docking never labelled
  affinity; tier-0/1 costs logged.
- Risk retired: unvalidated docking presented as evidence (bp §7.3).
- Effort: L.

## Phase 7 — Structure engine, tiers 3-4 (Boltzina, Boltz-2) + budget
- Objective: expensive re-scoring tiers under a GPU-hour budget.
- Deliverables: Boltzina on Vina poses; full Boltz-2 co-folding + affinity; budget config;
  GPU worker; per-tier retention tunable.
- Gate: cascade 10,000 -> ~50 completes within the config GPU-hour budget; every tier's
  retention and GPU-hours logged; no tier silently skipped.
- Risk retired: cost blow-up and unauditable cascade.
- Effort: M.

## Phase 8 — Discovery engine, interaction predicates, API
- Objective: Pareto prioritisation with machine-checkable interaction rules.
- Deliverables: Pareto ranking; review queues; compound dossiers; P1-P5 predicates as tests;
  FastAPI endpoints with required `uncertainty`/`abstention`; job state machine.
- Gate: P1-P5 pass over synthetic compounds; no favourable axis masks a `fail`; abstention
  propagates; API responses always carry uncertainty + abstention.
- Risk retired: one engine hiding another's liability (blueprint §7, AGENTS 1-4).
- Effort: L.

## Phase 9 — Productisation and reproducible release
- Objective: usable, reproducible flagship.
- Deliverables: dashboard; 10,000-compound end-to-end run; MLflow/DVC archive; frozen model
  versions; dataset/model cards; example campaign; Docker deployment.
- Gate: end-to-end 10,000 workflow from UI without manual scripts; full traceability tuple
  present; another researcher reproduces the documented benchmark.
- Risk retired: irreproducibility.
- Effort: L.