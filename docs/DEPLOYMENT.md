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

`docker compose up` starts exactly `api` and `web`. `postgres` and `redis` are commented out
in `docker-compose.yml`: no code reads `DATABASE_URL` or `REDIS_URL`, so starting them would
promise persistence and a broker that do not exist. Adding them is a separate persistence
work item. Both containers use `restart: unless-stopped`. The web container waits for
`api` to be healthy.

To build the images without Compose (CI does this on every push/PR):

```bash
docker build -f apps/api/Dockerfile -t ai-discovery-api:ci .
docker build -f apps/web/Dockerfile -t ai-discovery-web:ci .
```

## Environment variables actually read

| Variable | Consumer | Meaning |
|---|---|---|
| `API_BASE_URL` | web (`apps/web/app/page.tsx`) | Base URL for `/api/v1/models`, read per request in the standalone server. Default `http://localhost:8000`; Compose sets `http://api:8000`. |
| `MLFLOW_TRACKING_URI` | optional `benchmark_engine.reproduce.mlflow_archive` command | Local archive URI; unset means the archive's own default. Not used by the API. |
| `PORT` | Next standalone server | Listen port, set to `3000` in the image. |
| `HOSTNAME` | Next standalone server | Bind address, set to `0.0.0.0` in the image. |
| `NEXT_TELEMETRY_DISABLED` | Next build/runtime | Set to `1` in the image. |

The API reads no environment variables. Image-local `PYTHONDONTWRITEBYTECODE=1` and
`PYTHONUNBUFFERED=1` are Python runtime settings, not configuration inputs.

`DATABASE_URL` and `REDIS_URL` are deliberately not set or consumed. Anyone adding them must
also add the code that uses them and update this table.

## Healthchecks

- `/health/live` (API): process-level liveness only.
- `/health/ready` (API): HTTP 200 with `status: "ready"`, `scope: "in-process only"`, live
  counts of in-process libraries/jobs/screenings/benchmarks, and explicit
  `persistence/workers/inference: "not installed"`. It reports the in-process API as ready;
  it never claims an absent capability is ready.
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
- **No persistence.** No PostgreSQL, Redis, object store or job/result/dossier storage is
  wired. State lives in process and is lost on restart. `DATABASE_URL`/`REDIS_URL` are inert.
- **No real dataset or 10,000-compound campaign.** `datasets/fixtures/egfr_synthetic.csv` is
  synthetic; cards are marked `demonstration_only`. No favourable score is a safety or
  promising claim (AGENTS rules 1-4).

Readiness of the containers therefore means "the API/dashboard process is up", not "a
scientific campaign can be run". Keep abstention first-class: uncertain predictions are never
rendered as confident recommendations.
