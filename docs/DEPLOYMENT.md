# Deployment

Scope: local/research deployment of the API and dashboard only. This is not a production
science deployment; see the limits at the end.

## Build and run with Compose

From the repo root:

```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f api web
```

- API: <http://localhost:8000> (`/health/live`, `/health/ready`, `/openapi.json`).
- Web: <http://localhost:3000>.
- Stop: `docker compose down`.
- Dashboard: <http://localhost:3000>. The browser talks to same-origin `/api/...` routes in the
  Next app; those routes forward to the API using `API_BASE_URL`, so the browser never needs
  CORS or an internal Docker hostname.

## Dashboard workflow

The dashboard is a real screening client, not a read-only status page. From the browser:

1. Paste SMILES (one per line) and/or upload a `.smi`, `.csv` or `.txt` file, name the library
   and submit it. The 10,000-compound limit (spec §1) is enforced in the UI and stated beside
   the input. The browser parses the file and posts the resulting SMILES as JSON.
2. Start screening on the created library. The returned screening id and job id are shown.
   The button stays disabled while the API is unreachable, while the model registry reports no
   available rung, or before a library exists; the reason is displayed next to it.
3. Poll `/api/v1/jobs/{job_id}` through the proxy. Every recorded warning is shown, including
   absent docking tiers, synthetic-fixture training provenance and absent ADMET data. Terminal
   `COMPLETED_WITH_WARNINGS` is a normal outcome, not an error.
4. Read results, review queue and a per-compound dossier. Every prediction row carries its
   fixture-trained provenance inline, with abstention as a first-class verdict, its reasons,
   weighted-conformal interval, applicability domain, axis verdicts and the full traceability
   tuple. Rejected input structures appear as `invalid` rows with their reasons. No value is
   sorted into a ranking, called safe, promising or a measured binding affinity.

Deep links (`?library=…&screening=…&job=…&dossier=…`) are server-rendered from the API so a
screening can be inspected without client-side state.

`docker compose up` starts exactly `api` and `web`. The API uses a persistent SQLite volume
at `/data/platform.db`; `postgres` and `redis` are absent because this checkout has no external
broker implementation. Both containers use `restart: unless-stopped`. The web container waits
for `api` to be healthy.

To build the images without Compose (CI does this on every push/PR):

```bash
docker build -f apps/api/Dockerfile -t ai-discovery-api:ci .
docker build -f apps/web/Dockerfile -t ai-discovery-web:ci .
```

## Environment variables actually read

| Variable | Consumer | Meaning |
|---|---|---|
| `API_BASE_URL` | web (`apps/web/app/page.tsx`, `app/api/[...path]/route.ts`) | Base URL for request-time model/status reads and the same-origin proxy that forwards dashboard API calls. Default `http://localhost:8000`; Compose sets `http://api:8000`. |
| `MLFLOW_TRACKING_URI` | optional `benchmark_engine.reproduce.mlflow_archive` command | Local archive URI; unset means the archive's own default. Not used by the API. |
| `PORT` | Next standalone server | Listen port, set to `3000` in the image. |
| `HOSTNAME` | Next standalone server | Bind address, set to `0.0.0.0` in the image. |
| `NEXT_TELEMETRY_DISABLED` | Next build/runtime | Set to `1` in the image. |
| `DATABASE_URL` | API persistence | SQLAlchemy URL; Compose sets `sqlite:////data/platform.db`. |
| `AI_DISCOVERY_REPO_ROOT` | API data-root probes | Set to `/app` in the API image. |
| `REDIS_URL` | None | Deliberately not consumed; no broker worker exists. |

The API reads exactly one environment variable, `DATABASE_URL`. Image-local
`PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1` are Python runtime settings, not
configuration inputs.

`REDIS_URL` is intentionally inert; nothing in this checkout consumes it. `DATABASE_URL`
accepts a SQLAlchemy URL; PostgreSQL URLs require the `psycopg2-binary` dependency declared
by `discovery-engine` (installed from that package's metadata; it is not pinned in the API
image and has never been exercised here — PostgreSQL is untested). When `DATABASE_URL` is
unset the API writes a local SQLite file in the process temporary directory.

## Library upload route

`POST /api/v1/libraries` remains a JSON endpoint. The dashboard parses `.smi`, `.csv` and
`.txt` in the browser and posts the SMILES list with a client-computed `compound_count`; the
API still requires the count to equal the submitted SMILES length and rejects a mismatch.
No multipart endpoint was added: one route, one contract, no file-format parser on the server.
The 10,000-compound limit is enforced in both places.

## Abstained-prediction rule

One rule applies to every API surface (`/api/v1/predictions/egfr`, `/api/v1/predictions/admet`,
`/api/v1/screenings/{id}/results`, `/api/v1/screenings/{id}/review-queue` and
`/api/v1/compounds/{id}/dossier`): when `abstention.verdict` is `abstain` or `invalid`,
`prediction` is `null`. `predict` and `caution` may carry the measured point estimate.
`abstention.verdict` and `abstention.reasons` are required and shown prominently in every
case; a calibrated weighted-conformal interval and applicability-domain status remain visible
for an abstained prediction, while an invalid SMILES records the reason as absent uncertainty.
The internal prediction record keeps the measured estimate for audit, but no public surface
discloses it under an abstention verdict. This is covered by
`tests/test_screening_api.py::test_abstained_point_estimate_is_withheld_on_every_surface`.

`GET /api/v1/screenings/{id}/results` also returns `rejected[]` with each rejected input's
`compound_id`, `original_smiles`, `position`, `reason` and `verdict: "invalid"`. The dashboard
renders those rows as rejected structures, never as failed predictions or silent omissions.
The rejected count is disclosed in the screening-output panel whatever tab is open, so a
rejection is visible on first paint rather than only after switching to the results table.

## Storage layer

Persistence lives in `apps/api/storage.py`: one `Repository` interface with two
implementations, `InMemoryRepository` (tests) and `SqlAlchemyRepository` (SQLite by default,
PostgreSQL via `DATABASE_URL`). A generic `storage_records` table holds the JSON entities and
`storage_jobs` carries explicit state, checkpoint and timestamp columns, so a restarted API
reports the persisted state of a job instead of an in-process guess. There are no migrations:
`create_all` runs once at startup. For PostgreSQL the schema is created the same way; no
Alembic revision ever runs.

Screening jobs run in daemon threads inside the API process (`apps/api/runner.py`). The
`POST /api/v1/screenings` seam is a two-method `JobRunner` interface; a Celery/Redis worker can
replace `InProcessJobRunner` without touching the API or the pipeline. Nothing here claims
multi-process workers or an external broker.

## Healthchecks

- `/health/live` (API): process-level liveness only.
- `/health/ready` (API): HTTP 200 with the SQLAlchemy persistence backend, single-process
  runner scope, live entity counts, and explicit synthetic-fixture inference scope. It does
  not claim external workers or production science are installed.
- `GET /health` (web): HTTP 200 from the Next process, `scope: "web-process-only"`. It does
  not check the API. The dashboard's API status card checks `/api/v1/models` per request and
  shows unavailable when the API is down.

The Compose healthchecks hit these endpoints from inside each container. A failure means the
process or its HTTP server is down, not that a scientific capability has become available or
unavailable.

## Gates

Must pass before any deploy or release. From the repo root (Windows paths shown; on Linux/macOS
use `python` from the active environment):

```bat
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m benchmark_engine.reproduce.gate
.venv\Scripts\python.exe -m ruff check packages apps
cd apps\web && npm run build
```

The gate must print `GATE: PASS` and exit 0. CI runs the first three in the `test` job,
`npm ci && npm run build` in the `web` job, and both Docker builds in the `images` job.

The 10,000-compound screening load test is deliberately deselected by default (pytest marker
`load`, `addopts = -ra -m "not load"`). To opt in, run it once before a release:

```bat
.venv\Scripts\python.exe -m pytest tests\test_screening_load.py -q -m load
```

Its inputs are deterministic synthetic carbon-chain compounds, explicitly labelled as a
load-test input and never a compound library; it asserts the job reaches a terminal state,
no output is lost, every output is traceable, and abstention is present on every record.

`dvc.yaml` uses `python -m benchmark_engine.reproduce.gate --stage <name>` with the active
interpreter; `dvc repro` works on Windows, Linux and in a container without a hardcoded venv
path.

## Not yet deployable for production science

Deliberately absent in this checkout:

- **No trained frontier models.** Chemprop/CheMeleon and verified pretrained-weight artifacts
  are not installed; availability is probed, never assumed. Available classical baselines are
  measured on a small synthetic fixture only.
- **No docking binaries.** Vina, GNINA and PoseBusters runtimes and validated 1M17 assets are
  absent. Redocking RMSD stays unavailable; docking scores are never reported as measured
  binding affinity.
- **No GPU worker.** No Celery worker, GPU runtime or tier execution is deployed. Cascade
  costs are estimates, not measured GPU-hours.
- **No external broker or worker.** Screening jobs run in daemon threads in the API process.
  SQLite/PostgreSQL-backed entities and jobs survive restart, but Redis/Celery/GPU workers
  are not installed.
- **No real dataset or 10,000-compound campaign.** `datasets/fixtures/egfr_synthetic.csv` is
  synthetic; cards are marked `demonstration_only`. No favourable score is a safety or
  promising claim (AGENTS rules 1-4).

Readiness of the containers therefore means "the API/dashboard process is up", not "a
scientific campaign can be run". Keep abstention first-class: uncertain predictions are never
rendered as confident recommendations.
