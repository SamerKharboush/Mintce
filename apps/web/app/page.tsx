import Workspace from "./workspace";
import type {
  Dossier,
  Health,
  InitialState,
  JobRecord,
  Library,
  ModelAvailability,
  ReviewQueue,
  ScreeningResults,
  ServiceStatus,
} from "../lib/types";

export const dynamic = "force-dynamic";

// Read per request, not at module load, so a restarted container or a changed environment is
// picked up without a rebuild -- the behaviour docs/DEPLOYMENT.md documents for API_BASE_URL.
function apiBaseUrl(): string {
  return process.env.API_BASE_URL ?? "http://localhost:8000";
}

async function load<T>(base: string, path: string): Promise<T | null> {
  try {
    const response = await fetch(`${base}${path}`, { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

function one(value: string | string[] | undefined): string | undefined {
  return Array.isArray(value) ? value[0] : value;
}

export default async function Page({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const params = await searchParams;
  const apiBase = apiBaseUrl();
  const libraryId = one(params.library);
  const jobId = one(params.job);
  const screeningId = one(params.screening);
  const dossierId = one(params.dossier);

  const [modelsPayload, health, library, job, results, reviewQueue, dossier] = await Promise.all([
    load<{ models: ModelAvailability[] }>(apiBase, "/api/v1/models"),
    load<Health>(apiBase, "/health/ready"),
    libraryId ? load<Library>(apiBase, `/api/v1/libraries/${libraryId}`) : Promise.resolve(null),
    jobId ? load<JobRecord>(apiBase, `/api/v1/jobs/${jobId}`) : Promise.resolve(null),
    screeningId
      ? load<ScreeningResults>(apiBase, `/api/v1/screenings/${screeningId}/results`)
      : Promise.resolve(null),
    screeningId
      ? load<ReviewQueue>(apiBase, `/api/v1/screenings/${screeningId}/review-queue`)
      : Promise.resolve(null),
    dossierId ? load<Dossier>(apiBase, `/api/v1/compounds/${dossierId}/dossier`) : Promise.resolve(null),
  ]);

  // Keep the dossier deep link even if its screening is still running; every rendered value
  // comes from the API, never from a client-side guess.
  const models = modelsPayload?.models ?? [];
  const modelStatus: ServiceStatus = modelsPayload
    ? { ok: true, detail: "Connected to the live model registry." }
    : { ok: false, detail: "Model registry is unavailable." };
  const initialState: InitialState = {
    library,
    job,
    results,
    reviewQueue,
    dossier: dossier ?? results?.results[0] ?? reviewQueue?.candidates[0] ?? null,
  };
  return (
    <Workspace
      apiBaseUrl={apiBase}
      initialModels={models}
      initialModelStatus={modelStatus}
      initialHealth={health}
      initialState={initialState}
    />
  );
}
