# Molecular Intelligence & Discovery Platform

**Evidence before experiments.**

Molecular Intelligence is a research platform for evaluating compound libraries against a
biological target. It connects molecular standardisation, model evaluation, uncertainty and
abstention, structure-readiness checks, job execution, and compound dossiers in one
traceable workflow.

> **Research software, not medical advice or an experimental result.** The current EGFR
> inference path is trained on a small synthetic fixture to demonstrate the workflow. It
> does not establish real-world model performance or identify validated drug candidates.

![Molecular Intelligence dashboard preview](img/molecular_intelligence.png)

*Dashboard concept/readiness-view preview. The current dashboard also supports library
submission, screening progress, rejected-input disclosure, results, review queues, and
compound dossiers.*

## Why this approach is different

Drug-discovery models are easy to demo and difficult to trust. This project makes the
evidence and the limits part of the product:

- **Evaluation before performance claims.** Five split families, train-only preprocessing,
  leakage checks, contamination probes, and a reproducibility gate are part of the
  benchmark workflow.
- **Uncertainty can change the answer.** Calibrated intervals and applicability-domain
  checks feed an explicit `predict`, `caution`, `abstain`, or `invalid` outcome. Abstained
  estimates are withheld from public prediction surfaces.
- **One engine cannot hide another's liability.** ADMET, target, and structure axes remain
  distinct. P1–P5 decision rules are machine-checked; unsupported evidence does not become
  a favourable recommendation.
- **Scores keep their scientific meaning.** Docking and co-folding values are not labelled
  binding affinities. Missing runtimes, datasets, structures, and model weights are reported
  as absences rather than filled with invented metrics.
- **Results are inspectable.** A dossier connects the decision to its uncertainty, reasons,
  applicability domain, model/data provenance, and traceability tuple.
- **The workflow is usable end to end.** The dashboard accepts a library, starts and tracks
  a screening job, discloses rejected inputs, and presents results and dossiers.

These are the project's design goals and implemented contracts—not a claim that it is the
first or only platform to use any individual technique.

## Use cases

- **Medicinal chemistry research:** submit a SMILES library, inspect uncertainty and
  applicability-domain results, and review compounds that need human attention.
- **Assay planning:** keep target variant and assay identity explicit when reviewing
  evidence for EGFR wild-type biochemical IC50.
- **Model and benchmark development:** run the fixture-backed benchmark and inspect split,
  leakage, model-card, and artifact outputs before evaluating real, licensed datasets.
- **Platform integration:** use the FastAPI endpoints and persistent job/result records to
  connect a research UI or a future execution worker.
- **Infrastructure readiness:** verify which model and structure tools are actually
  installed before enabling higher-cost scientific stages.

## Current scope and scientific limits

The configured v1 target is human EGFR wild-type (CHEMBL203), biochemical IC50/pIC50, with
PDB 1M17 registered as the intended structure. The current local fixture is synthetic and
small; do not treat it as ChEMBL or as an experimental compound collection.

Implemented infrastructure includes:

- Molecular standardisation, descriptor/fingerprint representations, model-ladder
  evaluation, five split protocols, leakage/contamination checks, and reproducible
  benchmark artifacts.
- Fixture-trained classical EGFR inference with weighted-conformal uncertainty and
  abstention; labelled ADMET endpoints return explicit abstentions where no labelled
  training dataset is installed.
- A persistent SQLite repository, single-process in-process screening runner, API,
  interactive dashboard, job warnings, review queue, and traceable dossiers.
- DVC pipeline configuration, an optional MLflow archive, and Docker Compose deployment
  wiring.

Not currently available or validated here:

- Real frozen ChEMBL/AqSolDB/TDC/ExpansionRx/Polaris datasets and model weights for
  Chemprop/CheMeleon or MapLight/GIN.
- Installed and validated Vina/GNINA/PoseBusters/Boltz runtimes, prepared 1M17 assets, or a
  GPU worker.
- A distributed job broker/worker. Jobs execute in an API process thread; SQLite persists
  records, but this is not a horizontally scaled production worker architecture.
- A real-world 10,000-compound scientific campaign. The opt-in 10,000-row load test checks
  software throughput on synthetic inputs, not scientific validity.
- PostgreSQL runtime validation. SQLite is the exercised/default storage backend.

Accordingly, the platform does not claim that a molecule is safe or promising from model
scores, or that a screening result is a measured binding affinity. Abstention is a valid
outcome.

## Install and set up

### Prerequisites

- Python 3.12
- Node.js 22 and npm
- Git
- Docker Desktop only if using the Compose deployment

### Windows PowerShell

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e packages/chemops -e packages/trustbioeval `
  -e packages/benchmark_engine -e "packages/discovery_engine[dev]"
npm --prefix apps/web ci
```

If PowerShell blocks activation, use the interpreter directly as
`.venv\Scripts\python.exe` in the commands below.

### Linux or macOS

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e packages/chemops -e packages/trustbioeval \
  -e packages/benchmark_engine -e 'packages/discovery_engine[dev]'
npm --prefix apps/web ci
```

### Optional reproducibility and archive tools

To run the DVC pipeline, install DVC in the active Python environment:

```bash
python -m pip install dvc
dvc repro
```

To use the optional local MLflow archive:

```bash
python -m pip install -e 'packages/benchmark_engine[archive]'
python -m benchmark_engine.reproduce.mlflow_archive
```

The MLflow archive is explicitly tagged as a synthetic-fixture demonstration; it is not a
campaign archive or a model-weight registry.

## Run locally

Use two terminals from the repository root.

**Terminal 1 — API**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — web dashboard**

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
npm --prefix apps/web run dev
```

Open [http://localhost:3000](http://localhost:3000). The API docs are at
[http://localhost:8000/docs](http://localhost:8000/docs); health endpoints are
`/health/live` and `/health/ready`.

The API defaults to a SQLite file under the operating-system temporary directory. To choose
a persistent local database, set `DATABASE_URL` before starting the API, for example in
PowerShell:

```powershell
$env:DATABASE_URL = "sqlite:///C:/data/molecular-intelligence.db"
```

For a Compose deployment, run `docker compose up --build`; it uses a named SQLite volume.
Docker images have to be built on a host with a running Docker daemon. See
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for deployment details and limits.

## How to use

1. Open the dashboard and enter a library name.
2. Paste SMILES, one per line, or upload a `.smi`, `.txt`, or `.csv` file. The supported
   library limit is 10,000 input structures. Invalid structures are retained in the job
   record and shown as rejected with their reason.
3. Submit the library, then choose **Start screening**. The UI polls the persisted job and
   displays its observed state and recorded warnings. `COMPLETED_WITH_WARNINGS` is expected
   when scientific tools are unavailable; it does not mean missing stages ran.
4. Inspect the results and review queue. Abstention reasons, uncertainty interval, and
   applicability-domain status are shown alongside each prediction.
5. Open a compound dossier for its axis verdicts and the full traceability tuple. No
   `abstain` or `invalid` prediction exposes a point estimate.

The JSON API follows the same contracts. Useful entry points include:

- `POST /api/v1/libraries`
- `POST /api/v1/screenings`
- `GET /api/v1/jobs/{job_id}`
- `GET /api/v1/screenings/{screening_id}/results`
- `GET /api/v1/screenings/{screening_id}/review-queue`
- `GET /api/v1/compounds/{compound_id}/dossier`
- `GET /api/v1/models`

OpenAPI provides the complete endpoint and request/response definitions at `/docs`.

## Tests and reproducibility checks

From an activated environment:

```powershell
python -m pytest -q
python -m benchmark_engine.reproduce.gate
python -m ruff check packages apps tests
npm --prefix apps/web run build
```

The opt-in 10,000-compound software load test is excluded from the default test suite:

```powershell
python -m pytest -m load tests/test_screening_load.py -q
```

The reproducibility gate checks the committed fixture baseline, split manifests, leakage
results, and artifact completeness. It does not validate scientific claims on real-world
datasets.

## Project map

- [`blueprint.md`](blueprint.md) — product rationale and domain background.
- [`.scratch/flagship-spec/spec.md`](.scratch/flagship-spec/spec.md) — frozen engineering
  specification.
- [`.scratch/flagship-spec/plan.md`](.scratch/flagship-spec/plan.md) — phased implementation
  plan.
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — Compose, environment variables, health
  checks, and deployment boundaries.
- [`AGENTS.md`](AGENTS.md) — non-negotiable scientific rules for contributors.
- [`GLOSSARY.md`](GLOSSARY.md) and [`docs/adr/`](docs/adr/) — domain language and decisions.

Required Markdown documentation and project configuration directories are deliberately kept
in version control. `.gitignore` excludes local environments, generated caches, temporary
captures, and runtime artifacts; it does not hide the spec, README, CI, DVC, or deployment
documentation.
