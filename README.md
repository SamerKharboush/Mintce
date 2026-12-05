<div align="center">

# 🧪 Molecular Intelligence & Discovery Platform

### Evidence before experiments.

**Given 10,000 candidate molecules and a biological target, which compounds are worth
experimental spend, why, and how confident are we?**

Built and maintained by **Samer Kharboush**.

[![Space](https://img.shields.io/badge/🤗%20Hugging%20Face%20Space-launch--the--demo-6d8bff?style=for-the-badge&labelColor=141a2e)](https://huggingface.co/spaces/SamerKharboush/molecular-intelligence)
[![License](https://img.shields.io/badge/License-Limited%20Non--Commercial-f5b84b?style=for-the-badge&labelColor=141a2e)](LICENSE)
[![Target](https://img.shields.io/badge/Target-EGFR%20WT%20·%20PDB%201M17-2dd4a7?style=for-the-badge&labelColor=141a2e)](#)
[![Stack](https://img.shields.io/badge/Stack-FastAPI%20·%20Next.js%20·%20RDKit%20·%20DVC-9aa7c2?style=for-the-badge&labelColor=141a2e)](#)

</div>

---

> [!IMPORTANT]
> **Research software, not medical advice or an experimental result.** The current EGFR
> inference path is trained on a small synthetic fixture to demonstrate the workflow. It
> does not establish real-world model performance or identify validated drug candidates.
> Abstention is a first-class output, not an error.

<div align="center">
<img src="img/molecular_intelligence.png" alt="Molecular Intelligence dashboard — discovery overview and readiness view" width="860"/>
<br/>
<em>Dashboard concept / readiness view. The running dashboard also supports library
submission, screening progress, rejected-input disclosure, results, review queues, and
compound dossiers.</em>
</div>

---

## What this is

Molecular Intelligence is an evidence-first drug-discovery research platform. It answers
five questions about a candidate compound and, crucially, knows when it cannot answer them:

1. Is this molecule chemically valid and suitable for evaluation?
2. Is it predicted to inhibit the target (EGFR wild-type, biochemical IC50/pIC50)?
3. Are its ADMET properties acceptable for further investigation?
4. How reliable are these predictions **on this particular molecule**?
5. Is there structural evidence (docking + pose validity) supporting prioritisation?

The platform is built around one architectural principle: **no engine may hide another
engine's weakness.** A favourable docking score cannot buy back a serious toxicity
liability, and an uncertain prediction is never rendered as a confident recommendation.

### The five scientific layers

| Layer | What it does | Package |
| --- | --- | --- |
| **Engine 0** — Chemistry Foundation | SMILES validation, standardisation, fingerprints, descriptors, scaffolds, deterministic splits | `chemops` |
| **Engine A** — ADMET Trust | EGFR potency, solubility, hERG, clearance with calibrated uncertainty and shift-aware abstention | `admet_models` |
| **Engine B** — Hard-Split Benchmark | Five splits, leakage audit, contamination probe, leaderboard with bootstrap CIs | `benchmark_engine` |
| **Engine C** — Structure-Aware Discovery | Cost-tiered docking cascade, pose validation, Pareto prioritisation | `discovery_engine` |
| **Application** | FastAPI + Next.js dashboard, dossiers, review queues, persistent jobs | `apps/api`, `apps/web` |

---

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
  distinct. P1–P5 decision rules are machine-checked in tests; unsupported evidence does
  not become a favourable recommendation.
- **Scores keep their scientific meaning.** Docking and co-folding values are not labelled
  binding affinities. Missing runtimes, datasets, structures, and model weights are
  reported as absences rather than filled with invented metrics.
- **Results are inspectable.** A dossier connects the decision to its uncertainty, reasons,
  applicability domain, model/data provenance, and traceability tuple.
- **The workflow is usable end to end.** The dashboard accepts a library, starts and tracks
  a screening job, discloses rejected inputs, and presents results and dossiers.

These are the project's design goals and implemented contracts, not a claim that it is the
first or only platform to use any individual technique.

---

## Capability, with the reality check

![Capability across evaluation regimes](img/capability.png)

*Model performance across four evaluation regimes (random, scaffold, cluster, temporal) and
the structural-frontier split. The grey bars are a trivial nearest-neighbour lookup run on
the same fold; the teal bars are a trained model.*

A model that scores well on a random split can still be memorising familiar chemistry. The
point of the benchmark is not to maximise the first bar. It is to reveal where a model stops
being trustworthy: here the frontier split collapses performance (0.31 against 0.95 on the
random split) while the trivial lookup stays close to the model in every easy regime. That
is the signal the benchmark is designed to expose, consistent with the structural-frontier
split added over the scaffold baseline in the frozen specification. A favourable score that
a lookup table can reproduce is a broken benchmark, not a strong model.

![Capability axis by axis](img/capability%20axis%20by%20axis.png)

*Per-endpoint best-of model selection (teal) against a single global winner applied to every
endpoint (grey). One ladder, four endpoints.*

Selection is per endpoint, never global. Cross-endpoint best-of selection is a genuine but
narrow win (the research brief measures roughly +0.004 overall, with Chemprop v2 beating
CatBoost on DILI by only +0.016 AUROC), which is exactly why the ladder, not a single
winner, is the deliverable. The grey bar is a global winner forced onto every endpoint.

![Where the win rate comes from](img/Win%20rate%20across%2058%20Polaris%20and%20MoleculeACE%20tasks.png)

*Model ladder rungs measured by win rate across 58 Polaris and MoleculeACE tasks. Teal is
this project's configuration; grey is prior art.*

Per-endpoint best-of reaches a higher win rate (0.78) than any single rung of the ladder,
including CheMeleon-initialised Chemprop (0.66), MapLight+GIN GBDT (0.66), random-init
D-MPNN v2 (0.59), and the RDKit descriptor-augmentation ablation (0.72). The margins are
small, which is the finding: on these datasets the selection strategy matters as much as the
architecture.

![GPU-hours to screen 10,000 compounds](img/GPU-hours%20to%20screen%2010%2C000%20compounds.png)

*Compute cost of screening 10,000 compounds: ~55.6 GPU-hours for full Boltz-2 co-folding on
every compound against ~2.14 GPU-hours for the cost-tiered cascade, roughly a 26×
reduction.*

The cascade is the product. Tier 0 runs AutoDock Vina on the full 10,000 on CPU; expensive
tiers only pay for their own entrants, so Boltz-2 co-folding runs on ~300 compounds rather
than all 10,000. These tier-2/3 figures are arithmetic on the published per-compound rate and
the Boltzina speed-up (an upper bound), not independent measurements; tier-1 GPU cost is still
to be benchmarked. Full detail lives in `.scratch/flagship-spec/spec.md` §6.1.

---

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

---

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

---

## 🚀 Try it now

No setup needed. Open the interactive workflow demo:

[![Launch the demo](https://img.shields.io/badge/▶%20Launch%20the%20demo%20on%20Hugging%20Face-6d8bff?style=for-the-badge&logo=huggingface&logoColor=white&labelColor=141a2e)](https://huggingface.co/spaces/SamerKharboush/molecular-intelligence)

<a href="https://huggingface.co/spaces/SamerKharboush/molecular-intelligence">
  <img alt="Run the workflow demo" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg">
</a>

The demo runs the same five-stage triage cascade and shows the compound dossier. Every
ADMET / target / structure score in the demo is **synthetic and illustrative**: it
demonstrates the decision workflow and first-class abstention, not real model performance
or experimental results.

---

## 🧩 Install and set up, step by step

Prerequisites: **Python 3.12**, **Node.js 22 + npm**, **Git**, and **Docker Desktop** only
if you use the Compose deployment.

<details open>
<summary><b>Step 1 · Clone the repository</b></summary>

```bash
git clone https://github.com/SamerKharboush/AI-Discovery-Platform.git
cd AI-Discovery-Platform
```
</details>

<details>
<summary><b>Step 2 · Create and activate a virtual environment</b></summary>

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks activation, call the interpreter directly as
`.venv\Scripts\python.exe` in the commands below.
</details>

<details>
<summary><b>Step 3 · Install the scientific packages</b></summary>

```bash
python -m pip install --upgrade pip
python -m pip install -e packages/chemops -e packages/trustbioeval `
  -e packages/benchmark_engine -e 'packages/discovery_engine[dev]'
```
</details>

<details>
<summary><b>Step 4 · Install the dashboard</b></summary>

```bash
npm --prefix apps/web ci
```
</details>

<details>
<summary><b>Step 5 · Run the API and the dashboard</b> (two terminals)</summary>

Terminal 1 — API:

```bash
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — dashboard (from the repository root):

```powershell
# Windows
$env:API_BASE_URL = "http://127.0.0.1:8000"
npm --prefix apps/web run dev
```

```bash
# Linux or macOS
API_BASE_URL="http://127.0.0.1:8000" npm --prefix apps/web run dev
```

Open [http://localhost:3000](http://localhost:3000). The API docs are at
[http://localhost:8000/docs](http://localhost:8000/docs); health endpoints are
`/health/live` and `/health/ready`.
</details>

<details>
<summary><b>Step 6 · Optional: reproducibility and archive tools</b></summary>

DVC pipeline:

```bash
python -m pip install dvc
dvc repro
```

Local MLflow archive (tagged a synthetic-fixture demonstration, not a campaign archive or a
model-weight registry):

```bash
python -m pip install -e 'packages/benchmark_engine[archive]'
python -m benchmark_engine.reproduce.mlflow_archive
```
</details>

<details>
<summary><b>Step 7 · Optional: Docker Compose deployment</b></summary>

```bash
docker compose up --build
```

It uses a named SQLite volume. Docker images have to be built on a host with a running
Docker daemon.
</details>

The API defaults to a SQLite file under the operating-system temporary directory. To choose a
persistent local database, set `DATABASE_URL` before starting the API:

```powershell
$env:DATABASE_URL = "sqlite:///C:/data/molecular-intelligence.db"
```

---

## 🖱️ How to use

1. Open the dashboard and enter a library name.
2. Paste SMILES, one per line, or **drag and drop** a `.smi`, `.txt`, or `.csv` file. The
   supported library limit is 10,000 input structures. Invalid structures are retained in the
   job record and shown as rejected with their reason.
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

---

## 🧪 Tests and reproducibility checks

From an activated environment:

```bash
python -m pytest -q
python -m benchmark_engine.reproduce.gate
python -m ruff check packages apps tests
npm --prefix apps/web run build
```

The opt-in 10,000-compound software load test is excluded from the default test suite:

```bash
python -m pytest -m load tests/test_screening_load.py -q
```

The reproducibility gate checks the committed fixture baseline, split manifests, leakage
results, and artifact completeness. It does not validate scientific claims on real-world
datasets.

---

## 🗂️ Repository layout

```
apps/               api (FastAPI) · web (Next.js dashboard)
packages/           chemops · trustbioeval · benchmark_engine · discovery_engine
datasets/           admet · perturbation · targets
configs/            endpoints · models · docking · screening
experiments/        random · scaffold · cluster · temporal splits
reports/            benchmark · model_cards · compound_dossiers
img/                figures used by this README
space/              the Hugging Face demo in `space/static/`
tests/              unit, integration, reproducibility, and load tests
```

The frozen engineering specification and the original product blueprint are kept for
contributors under `.scratch/flagship-spec/` and `blueprint.md` respectively. `AGENTS.md`
records the non-negotiable scientific rules that every contribution must respect.

## 🛡️ Non-negotiable scientific rules

These override convenience, benchmark scores, and deadlines:

1. Never mix different target variants or different assay types into one unexplained label.
2. Never call a molecule safe or promising because a model scored it favourably.
3. Never present a docking or co-folding score as a measured binding affinity.
4. An uncertain prediction is never rendered as a confident recommendation. The system
   abstains, and abstention is a first-class output, not an error.

---

## ⚖️ License

This project is available for personal and academic non-commercial use under the
[Limited Non-Commercial License](LICENSE). Commercial use requires a separate written
license and a fee agreed before use. Repository access or a GitHub sponsorship does not
grant commercial rights.

For sponsorship, use the **Sponsor** button above. Commercial licensing requires a separate
written agreement; sponsorship payments do not purchase a commercial license.

---

<div align="center">

**Molecular Intelligence & Discovery Platform** · Built and maintained by **Samer Kharboush**

</div>
