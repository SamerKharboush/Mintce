# AI Discovery Platform — Phase 1

Evidence-first molecular discovery platform. Long-form product thinking: `blueprint.md`.
Frozen engineering spec: `.scratch/flagship-spec/spec.md`.
Build, run and gate commands: [`docs/DEPLOYMENT.md`](./docs/DEPLOYMENT.md).

## Implementation status

- Phase 1: evaluation harness, five splits, leakage audit and reproducibility gate.
- Phase 2: dataset catalog and licence/censorship contracts.
- Phase 5: temperature scaling, weighted conformal prediction, applicability domain and
  first-class abstention objects are implemented in `trustbioeval`.
- Phase 6-8: structure registry, cascade planning/telemetry contracts, pose acceptance,
  Pareto ranking, P1-P5 predicates, job state machine and FastAPI contract surfaces are
  implemented; scientific structure/model execution remains gated on verified local assets
  and runtimes.
- Phase 3-4: classical Ridge/RF families and the frozen model ladder registry are
  available; Chemprop/CheMeleon execution still requires the external weight/runtime
  artifacts and is never represented by fabricated metrics.
- Phase 9: Docker Compose and the Next.js dashboard shell are provided. Real data
  acquisition, GPU worker deployment and external model execution remain gated artifacts,
  not local guesses.

**Phase 1 state.** Chemistry (`chemops`), five-way splits, leakage audit, lookup probe,
metrics (`trustbioeval`), leaderboard, dataset catalog and reproducibility gate are built.
No real dataset is present and this run has no network. The rebuild below uses the labelled
synthetic fixture `datasets/fixtures/egfr_synthetic.csv`; it proves the harness is wired,
not that ChEMBL/TDC/AqSolDB/ExpansionRx/Polaris have been acquired or frozen.

## Model ladder runner (Phases 3-4)

Entry point (`packages/benchmark_engine/src/benchmark_engine/models/runner.py`):

```python
from pathlib import Path
from benchmark_engine.models import LadderRunner, LabelledTable, write_ladder_artifacts

def evaluate(table: LabelledTable, out_dir: Path) -> None:
    # A table represents one endpoint, target variant, and assay type.
    runner = LadderRunner(task=table.task)  # dataset version is taken from the table
    evaluation = runner.run(table)
    write_ladder_artifacts(evaluation, out_dir)
```

Behaviour:

- **Five splits, five seeds.** The runner builds each fold only through the existing
  `benchmark_engine.splits` engine at the spec §5.1 nominal 80/10/10 fractions (grouping may
  shift the achieved counts, which is recorded per row as `n_train`/`n_test`), and trains every
  available rung on exactly five distinct seeds (default 42–46); any other seed count or a
  repeated seed is refused. Per-seed values are retained through the leaderboard's own
  `SeedSeries`, and every row references the measured split manifest hash.
- **Train-only preprocessing.** Featurisation is fitted on the train molecules only; the
  recorded train statistics are compared after the test transform and the run aborts if a
  transform moved them (spec §3.7 invariant 7). Splits failing the leakage audit abort the run.
- **Metrics and intervals.** Metric values come from `trustbioeval.metrics` only. Every metric's
  interval is a grouped bootstrap over held-out compounds clustered by standardised parent; each
  draw recomputes the metric from labels and predictions for every seed, then averages over the
  five seeds. ECE is recomputed from labels and positive-class probabilities. Undefined bootstrap
  draws (for example one-class AUROC/AUPRC resamples) make the interval unavailable with an
  explicit reason; unavailable bounds are JSON `null`, never `NaN`. Undefined metric values are
  likewise recorded with a reason rather than silently dropped.
- **Unfiltered coverage.** Phase 3 applies no abstention gate and evaluates every prediction, so
  the leaderboard records `abstention_coverage=1.0`; this is not a selective-prediction result.
- **Unavailable rungs are facts, not rows.** `gbdt-maplight-gin`, `chemprop-v2-random` and
  `chemprop-v2-chemeleon` are probed for their runtime/artifacts and recorded as
  `UnavailableRung` records with the reason; they never appear as leaderboard rows and their
  model cards carry no metrics. `ridge` is a regression baseline and is recorded as skipped on
  classification endpoints rather than substituted.
- **Artifacts.** `write_ladder_artifacts` writes `ladder_leaderboard.json`,
  `ladder_metrics.json`, per-seed held-out `ladder_predictions.json`,
  `unavailable_rungs.json`, `ladder_selection.json` and one YAML card per
  (endpoint, model) under `model_cards/`, each validated against
  `trustbioeval.cards.MODEL_CARD_SCHEMA`.
- **Phase 4 selection.** The per-endpoint best-of record uses the scaffold fold's frozen
  `validation_ids`, MAE (regression) or AUROC (classification), five-seed mean, and a stable
  tie-break. Its split-manifest hash and full candidate/exclusion list are recorded. The
  leaderboard's held-out test metrics are explicitly refused as selection input; the random
  split is never used to choose a model, and no global winner is imposed across endpoints.
- **Descriptor ablation and weight provenance.** `rf-morgan+rdkit217` appends the installed
  RDKit descriptor-function list to Morgan fingerprints with train-only preprocessing; cards
  record the measured descriptor names and count. CheMeleon remains unavailable while the
  runtime or a real artifact with verified SHA-256 provenance is absent; the card records that
  status without fabricated weights or metrics.
- **Phase 5 calibration gate.** Calibration emits its thresholds from held-out calibration and
  validation data. Shift-weighted coverage and risk are calculated on the same accepted set
  produced by the public abstention and applicability-domain rules; an infeasible constraint
  raises rather than returning a passing-looking record. The unweighted split-conformal
  comparison remains covered by the seeded covariate-shift regression/classification tests.
- **Phase 6 structure gate.** The registry pins the requested 1M17 / CHEMBL203 wild-type
  identity and hashes only locally registered assets. In this checkout, no structure,
  native-ligand or prepared-receptor file and no Vina, GNINA or PoseBusters runtime is
  available. Redocking RMSD therefore remains `null`, pose acceptance requires explicit
  symmetry-corrected RMSD and measured geometry checks, and contract tests do not claim the
  scientific redocking gate passed.
- **Phase 7 cascade gate.** The four-tier retention plan is recorded independently from
  execution. Boltzina and Boltz-2 costs are derived estimates, not measured GPU-hours, while
  GNINA's unknown GPU cost remains `null`; the planning budget therefore cannot pass on
  incomplete estimates. Execution summaries require measured GPU-hours and wall time for
  every completed tier, explicit reasons for unavailable/skipped tiers, and actual upstream
  retained counts. No GPU worker or tier execution is claimed in this checkout.
- **Phase 8 discovery/API gate.** P1-P5 are applied by the compound-evidence decision
  function and exercised through the decisions API. Prediction schemas require uncertainty
  and abstention; the docking API exposes only `docking_score`. Model availability is
  probed rather than invented. Screening results, review queues, dossiers, model cards, and
  benchmark leaderboards remain explicitly unavailable until persistence and execution
  workers are installed; queued jobs do not return success-shaped empty outputs.
- **Phase 9 release gate.** The dashboard reports live model availability and blocks campaign
  start while required inputs/services are absent. DVC reproduces the synthetic fixture
  pipeline and MLflow can archive its artifacts as `demonstration_only`; neither is a
  10,000-compound campaign. The fixture is small and synthetic, no full campaign traceability
  tuple or model-weight archive exists, and Docker could not be run because its daemon is
  unavailable in this environment.
- **Synthetic-fixture caveat.** Running this over `datasets/fixtures/egfr_synthetic.csv`
  demonstrates the protocol. Every card is marked `demonstration_only: true` and no model
  score is ever a safety or promising claim (AGENTS rules 1–4): the folds are tiny, and a
  favourable MAE on the synthetic fixture says nothing about a real endpoint.

## Reproduce Phase 1 (Windows)

From **cmd.exe**:

```bat
cd /d C:\Users\Samer\Documents\GitHub\AI-Discovery-Platform
.venv\Scripts\python.exe -m benchmark_engine.reproduce.gate
```

From PowerShell:

```powershell
Set-Location C:\Users\Samer\Documents\GitHub\AI-Discovery-Platform
.\.venv\Scripts\python.exe -m benchmark_engine.reproduce.gate
```

Exit code 0 means `GATE: PASS`. The command runs six stages in order and then verifies:

1. `curation` — read fixture, standardise structures with `chemops`, apply the censored and
   EGFR label rules; censored rows are excluded from primary.
2. `splits` — random, scaffold, cluster, temporal and structural-frontier; write full
   manifests (with `created_at`), canonical manifests and their hashes.
3. `audit` — leakage audit on all five folds; every overlap count is measured.
4. `probe` — trivial nearest-neighbour lookup on all five folds.
5. `leaderboard` — five measured seeds per split, bootstrap CIs, rows referencing the
   manifest hash.
6. `artifacts` — twelve-file artifact set into `artifacts/repro/run/artifacts` plus a real
   `environment.lock` at the repo root.
7. `verify` — compare rebuilt canonical manifests and reports to
   `artifacts/repro/committed/`, check the RDKit pin against the installed environment,
   and check artifact completeness.

To regenerate the committed baseline deliberately (it is measured from the fixture, never
hand-written):

```bat
.venv\Scripts\python.exe -m benchmark_engine.reproduce.gate --commit-baseline
```

Run the tests:

```bat
.venv\Scripts\python.exe -m pytest -q
```

### DVC and MLflow archive

`dvc.yaml` declares the same seven steps as DVC stages with explicit deps and outs. DVC is
initialized for this checkout, analytics are disabled, and `dvc repro` passes using the local
fixture. `environment.lock` remains Git-tracked; the reproducibility artifacts are also
stored in DVC's local cache. No DVC remote is configured, so the cache is not a shared archive.

To archive the current reproducibility artifact set in a local MLflow SQLite store, install
the optional dependency and run:

```powershell
.venv\Scripts\python.exe -m pip install -e "packages/benchmark_engine[archive]"
.\.venv\Scripts\python.exe -m benchmark_engine.reproduce.mlflow_archive
```

The archive records its synthetic-demonstration status, un-frozen dataset, absent model-weight
artifacts, and incomplete campaign traceability as tags/manifest fields. It does not claim
that a biological screening campaign was run.

## Manifest byte-equality

A full split manifest carries `created_at`, a wall-clock timestamp, so literal byte equality
of the whole file across rebuilds is impossible. `SplitManifest.canonical_json()` serialises
the compared payload (config fields, id hashes, counts, achieved fractions) and excludes
`created_at`; `manifest_hash()` is SHA-256 over that canonical string. The gate compares
canonical bytes and hashes; the timestamp stays in `manifests/*.json` as provenance, outside
the compared payload. A perturbed config changes the hash and fails the gate.

## Datasets and licences

`configs/datasets/catalog.yaml` has one entry per spec §3 source, with the fields ticket 09
requires. Unknown values are the literal `[NEEDS VERIFICATION]`, accepted by the existing
card validator and never replaced with a guess. `licenses/datasets.csv` records the three
licences the spec states and placeholders for the rest. An unresolved licence blocks
redistribution (`may_redistribute`) but never internal evaluation (`may_use_internally`).

`freeze_entry()` measures checksum and row count from a real CSV. Until real data exists,
the freeze mechanism is proven on the fixture in tests only. No real dataset was downloaded
or fabricated in this run.
