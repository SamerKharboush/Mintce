# AI Discovery Platform — Phase 1

Evidence-first molecular discovery platform. Long-form product thinking: `blueprint.md`.
Frozen engineering spec: `.scratch/flagship-spec/spec.md`.

## Implementation status

- Phase 1: evaluation harness, five splits, leakage audit and reproducibility gate.
- Phase 2: dataset catalog and licence/censorship contracts.
- Phase 5: temperature scaling, weighted conformal prediction, applicability domain and
  first-class abstention objects are implemented in `trustbioeval`.
- Phase 6-8: structure registry, four-tier cascade budget, pose acceptance, Pareto ranking,
  P1-P5 predicates, job state machine and FastAPI contract surfaces are implemented.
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

### DVC

`dvc.yaml` declares the same seven steps as DVC stages with explicit deps and outs. DVC is
**not installed** in this environment, so the plain-Python command above is the documented
gate here. Where DVC is installed, `dvc repro` runs the same stage functions via
`--stage <name>`.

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
