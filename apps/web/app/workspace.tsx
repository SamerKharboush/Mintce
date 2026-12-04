"use client";

import { useEffect, useMemo, useState } from "react";
import type {
  Abstention,
  Dossier,
  Health,
  InitialState,
  JobRecord,
  Library,
  ModelAvailability,
  RejectedCompound,
  ReviewQueue,
  ScreeningJob,
  ScreeningResults,
  ServiceStatus,
  Uncertainty,
} from "../lib/types";

const TERMINAL = new Set(["COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED", "CANCELLED"]);
const MAX_LIBRARY_COMPOUNDS = 10_000;
const POLL_MS = 1200;

type Props = {
  apiBaseUrl: string;
  initialModels: ModelAvailability[];
  initialModelStatus: ServiceStatus;
  initialHealth: Health | null;
  initialState: InitialState;
};

type Tab = "dossier" | "results" | "review" | "models";

function isTerminal(state: string | null | undefined): boolean {
  return state ? TERMINAL.has(state) : false;
}

function provenanceShort(text: string): string {
  return text.startsWith("trained on synthetic fixture")
    ? "SYNTHETIC-FIXTURE TRAINING — wiring demonstration, not a validated scientific result"
    : text;
}

function verdictTone(verdict: string): string {
  if (verdict === "predict" || verdict === "pass") return "tone-ready";
  if (verdict === "caution" || verdict === "review") return "tone-amber";
  return "tone-blocked";
}

function predictionValue(prediction: number | null, abstention: Abstention): string {
  if (prediction !== null) return prediction.toFixed(4);
  return abstention.verdict === "invalid" ? "invalid input" : "withheld (abstained)";
}

function formatInterval(uncertainty: Uncertainty): string {
  if (uncertainty.method.startsWith("absent:")) return `absent: ${uncertainty.method.slice(7)}`;
  return `[${uncertainty.interval[0].toFixed(4)}, ${uncertainty.interval[1].toFixed(4)}]`;
}

function applicabilityText(domain: Dossier["applicability_domain"]): string {
  return domain
    ? `${domain.status} / ${domain.similarity.toFixed(4)}`
    : "absent: no applicability domain recorded in this dossier";
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof payload?.detail === "string" ? payload.detail : `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return payload as T;
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path, { cache: "no-store" });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof payload?.detail === "string" ? payload.detail : `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return payload as T;
}

function StatusMark({ ready }: { ready: boolean }) {
  return <span className={`status-mark ${ready ? "status-ready" : "status-blocked"}`} aria-hidden="true" />;
}

function statusClass(state: string | null | undefined): string {
  if (!state) return "text-muted";
  if (state === "COMPLETED") return "text-ready";
  if (state === "COMPLETED_WITH_WARNINGS") return "text-amber";
  if (state === "FAILED" || state === "CANCELLED") return "text-blocked";
  return "text-amber";
}

function parseSmiles(text: string): string[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith("#"));
}

function parseSmilesFile(content: string, name: string): string[] {
  const lines = content
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith("#"));
  if (name.toLowerCase().endsWith(".csv")) {
    return lines.map((line, index) => {
      const cells = line.split(",");
      if (index === 0 && /smiles/i.test(cells[0])) return "";
      return (cells[0] ?? "").trim().replace(/^"|"$/g, "");
    }).filter(Boolean);
  }
  return lines.map((line) => line.split(/[,\s\t]+/)[0]?.trim() ?? "").filter(Boolean);
}

function traceRows(dossier: Dossier): Array<[string, string]> {
  return [
    ["screening_id", dossier.traceability.screening_id],
    ["dataset_version", dossier.traceability.dataset_version],
    ["curation_version", dossier.traceability.curation_version],
    ["split_protocol", dossier.traceability.split_protocol],
    ["model_version", dossier.traceability.model_version],
    ["model_hash", dossier.traceability.model_hash],
    ["protein_structure_version", dossier.traceability.protein_structure_version],
    ["docking_protocol_version", dossier.traceability.docking_protocol_version],
    ["software_environment", dossier.traceability.software_environment],
    ["timestamp", dossier.traceability.timestamp],
  ];
}

export default function Workspace(props: Props) {
  const [models, setModels] = useState(props.initialModels);
  const [modelStatus, setModelStatus] = useState(props.initialModelStatus);
  const [health, setHealth] = useState<Health | null>(props.initialHealth);
  const [library, setLibrary] = useState<Library | null>(props.initialState.library);
  const [job, setJob] = useState<JobRecord | null>(props.initialState.job);
  const [results, setResults] = useState<ScreeningResults | null>(props.initialState.results);
  const [reviewQueue, setReviewQueue] = useState<ReviewQueue | null>(props.initialState.reviewQueue);
  const [dossier, setDossier] = useState<Dossier | null>(props.initialState.dossier);
  const [stateHistory, setStateHistory] = useState<string[]>(
    props.initialState.job ? [props.initialState.job.state] : []
  );
  const [libraryName, setLibraryName] = useState("EGFR screening library");
  const [smilesText, setSmilesText] = useState("");
  const [activeTab, setActiveTab] = useState<Tab>(props.initialState.dossier ? "dossier" : "results");
  const [busy, setBusy] = useState<"library" | "screening" | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const availableCount = models.filter((model) => model.available).length;
  const liveModels = modelStatus.ok && models.length > 0;
  const screeningEnabled = liveModels && library !== null && busy !== "screening";
  const screeningBlocker = !modelStatus.ok
    ? modelStatus.detail
    : !liveModels
      ? "Model registry is empty; no screening can be started."
      : !library
        ? "Submit a library before starting a screening."
        : busy === "screening"
          ? "Submitting screening request."
          : null;

  const selectedProvenance = useMemo(() => {
    const source = dossier ?? results?.results[0] ?? reviewQueue?.candidates[0] ?? null;
    return source?.training_provenance ?? "No prediction dossier loaded yet.";
  }, [dossier, results, reviewQueue]);

  useEffect(() => {
    if (!job?.state) return;
    setStateHistory((history) =>
      history[history.length - 1] === job.state ? history : [...history, job.state]
    );
  }, [job?.state]);

  async function refreshHealth() {
    try {
      const next = await getJson<Health>("/api/health/ready");
      setHealth(next);
    } catch {
      // health is informative only; model status already shows API reachability
    }
  }

  async function loadTerminalOutputs(screeningId: string, preferredCompound?: string) {
    const [nextResults, nextReview] = await Promise.all([
      getJson<ScreeningResults>(`/api/screenings/${screeningId}/results`),
      getJson<ReviewQueue>(`/api/screenings/${screeningId}/review-queue`),
    ]);
    setResults(nextResults);
    setReviewQueue(nextReview);
    const candidateId =
      preferredCompound ??
      dossier?.compound_id ??
      nextResults.results[0]?.compound_id ??
      nextReview.candidates[0]?.compound_id ??
      null;
    if (candidateId) {
      try {
        const nextDossier = await getJson<Dossier>(`/api/compounds/${candidateId}/dossier`);
        setDossier(nextDossier);
      } catch {
        setDossier(nextResults.results[0] ?? nextReview.candidates[0] ?? null);
      }
    } else {
      setDossier(null);
    }
    await refreshHealth();
  }

  useEffect(() => {
    if (!job || isTerminal(job.state)) return;
    let cancelled = false;
    const timer = setInterval(async () => {
      try {
        const nextJob = await getJson<JobRecord>(`/api/jobs/${job.job_id}`);
        if (cancelled) return;
        setJob(nextJob);
        if (isTerminal(nextJob.state)) {
          await loadTerminalOutputs(nextJob.screening_id);
        }
      } catch (pollError) {
        if (!cancelled) setError(pollError instanceof Error ? pollError.message : String(pollError));
      }
    }, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [job?.job_id, job?.state]);

  async function onFile(file: File | null) {
    if (!file) return;
    const content = await file.text();
    const parsed = parseSmilesFile(content, file.name);
    setSmilesText(parsed.join("\n"));
    setMessage(`Loaded ${parsed.length} SMILES line(s) from ${file.name}.`);
    setError(null);
  }

  async function submitLibrary() {
    const smiles = parseSmiles(smilesText);
    if (!libraryName.trim()) {
      setError("Library name is required.");
      return;
    }
    if (smiles.length === 0) {
      setError("Provide at least one SMILES line or upload a file.");
      return;
    }
    if (smiles.length > MAX_LIBRARY_COMPOUNDS) {
      setError(`Library limit is ${MAX_LIBRARY_COMPOUNDS} compounds; got ${smiles.length}.`);
      return;
    }
    setBusy("library");
    setError(null);
    try {
      const created = await postJson<Library>("/api/libraries", {
        name: libraryName.trim(),
        compound_count: smiles.length,
        smiles,
        origin: "ui",
      });
      setLibrary(created);
      setJob(null);
      setResults(null);
      setReviewQueue(null);
      setDossier(null);
      setMessage(`Library ${created.id} created with ${created.compound_count} compounds.`);
      await refreshHealth();
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : String(submitError));
    } finally {
      setBusy(null);
    }
  }

  async function startScreening() {
    if (!library) return;
    setBusy("screening");
    setError(null);
    try {
      const screening = await postJson<ScreeningJob>("/api/screenings", {
        library_id: library.id,
        target_variant: "wild-type",
        assay_type: "biochemical_ic50",
      });
      const nextJob = await getJson<JobRecord>(`/api/jobs/${screening.job_id}`);
      setJob(nextJob);
      setResults(null);
      setReviewQueue(null);
      setDossier(null);
      setMessage(`Screening ${screening.screening_id} queued as job ${screening.job_id}.`);
      if (isTerminal(nextJob.state)) {
        await loadTerminalOutputs(nextJob.screening_id);
      }
    } catch (startError) {
      setError(startError instanceof Error ? startError.message : String(startError));
    } finally {
      setBusy(null);
    }
  }

  async function openDossier(compoundId: string) {
    setError(null);
    try {
      const next = await getJson<Dossier>(`/api/compounds/${compoundId}/dossier`);
      setDossier(next);
      setActiveTab("dossier");
    } catch (openError) {
      setError(openError instanceof Error ? openError.message : String(openError));
    }
  }

  const warnings = job?.warnings ?? [];

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Molecular Intelligence home">
          <span className="brand-mark" aria-hidden="true">M</span>
          <span>MOLECULAR <strong>INTELLIGENCE</strong></span>
        </a>
        <span className="environment-tag">RESEARCH ENVIRONMENT</span>
      </header>

      <section className="hero">
        <div className="eyebrow"><span className="eyebrow-line" /> DISCOVERY WORKSPACE</div>
        <div className="hero-row">
          <div>
            <h1>Evidence before<br /><span>experiments.</span></h1>
            <p className="hero-copy">
              Run a screening against the live fixture-trained EGFR workflow. Every shown prediction
              carries synthetic-fixture provenance, explicit uncertainty and a first-class abstention verdict.
            </p>
          </div>
          <div className="workflow-state">
            <StatusMark ready={modelStatus.ok && liveModels} />
            <div>
              <span className="state-label">CAMPAIGN WORKFLOW</span>
              <strong>{modelStatus.ok && liveModels ? "Available (fixture scope)" : "Not enabled"}</strong>
              <small>{screeningBlocker ?? "Ready for a library submission in this environment."}</small>
            </div>
          </div>
        </div>
      </section>

      <section className="status-grid" aria-label="Platform readiness">
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={modelStatus.ok} /> API</div>
          <strong>{modelStatus.ok ? "Connected" : "Unavailable"}</strong>
          <p>{modelStatus.detail}</p>
        </article>
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={availableCount > 0} /> INFERENCE</div>
          <strong>{availableCount > 0 ? "Fixture-trained wiring" : "Unavailable"}</strong>
          <p>{provenanceShort(selectedProvenance)}</p>
        </article>
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={false} /> STRUCTURE PIPELINE</div>
          <strong>Blocked</strong>
          <p>Docking, pose validation and co-folding remain absent. Absences are reported as warnings, not simulated scores.</p>
        </article>
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={modelStatus.ok} /> RESULTS STORAGE</div>
          <strong>{health ? health.persistence : "Persisted via API"}</strong>
          <p>
            {health
              ? `${health.libraries} libraries, ${health.jobs} jobs, ${health.screenings} screenings. ${health.workers}.`
              : "Libraries, jobs, dossiers and review queues are stored through the API."}
          </p>
        </article>
      </section>

      <section className="content-grid">
        <article className="panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">SCREENING CONTROL</div>
              <h2>Submit, run, observe.</h2>
            </div>
            <span className="count-pill">{library ? `${library.compound_count} compounds` : "no library"}</span>
          </div>

          <div className="form-grid">
            <label className="field">
              <span>Library name</span>
              <input value={libraryName} onChange={(event) => setLibraryName(event.target.value)} maxLength={120} />
            </label>
            <label className="field">
              <span>Upload .smi / .csv / .txt</span>
              <input type="file" accept=".smi,.csv,.txt,text/plain,text/csv" onChange={(event) => void onFile(event.target.files?.[0] ?? null)} />
            </label>
          </div>

          <label className="field">
            <span>SMILES (one per line; limit {MAX_LIBRARY_COMPOUNDS})</span>
            <textarea
              value={smilesText}
              onChange={(event) => setSmilesText(event.target.value)}
              rows={8}
              placeholder={"CCO\nc1ccccc1\nCC(=O)Oc1ccccc1C(=O)O"}
            />
          </label>

          <div className="action-row">
            <button className="action-button" type="button" onClick={() => void submitLibrary()} disabled={busy === "library"}>
              {busy === "library" ? "Submitting library…" : "Submit library"}
            </button>
            <button
              className="action-button primary"
              type="button"
              onClick={() => void startScreening()}
              disabled={!screeningEnabled}
              title={screeningBlocker ?? undefined}
            >
              {busy === "screening" ? "Starting…" : "Start screening"} <span aria-hidden="true">→</span>
            </button>
          </div>
          <p className="panel-footnote">
            <code>compound_count</code> is sent by the client as the number of submitted SMILES lines. The API also accepts
            it and rejects a mismatch. File upload is parsed in-browser into JSON; no multipart upload is added.
          </p>

          {message ? <p className="notice notice-ok">{message}</p> : null}
          {error ? <p className="notice notice-error">{error}</p> : null}

          <div className="protocol-row"><span>Library</span><strong>{library ? `${library.name} (${library.id})` : "not submitted"}</strong></div>
          <div className="protocol-row"><span>Screening / job</span><strong>{job ? `${job.screening_id} / ${job.job_id}` : "not started"}</strong></div>
          <div className="protocol-row"><span>Job state</span><strong className={statusClass(job?.state)}>{job?.state ?? "none"}</strong></div>
          {stateHistory.length > 0 ? (
            <div className="state-strip">
              <div className="eyebrow">OBSERVED JOB STATES</div>
              <ol className="state-list">
                {stateHistory.map((state, index) => (
                  <li key={`${state}-${index}`}><span className={`verdict-pill ${statusClass(state) === "text-ready" ? "tone-ready" : "tone-amber"}`}>{state}</span></li>
                ))}
              </ol>
            </div>
          ) : null}

          {warnings.length > 0 ? (
            <div className="warning-box">
              <div className="eyebrow">RECORDED WARNINGS</div>
              <ul className="warning-list">
                {warnings.map((warning, index) => (
                  <li key={`${warning.stage}-${warning.reason}-${index}`}>
                    <span className="warning-stage">{warning.stage}{warning.tier ? `/${warning.tier}` : ""}</span>
                    <span>{warning.reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="panel-footnote">Warnings appear here when the job records them. Absent structure tiers and fixture provenance are warnings, not hidden state.</p>
          )}
        </article>

        <aside className="panel">
          <div className="eyebrow">CAMPAIGN PROTOCOL</div>
          <h2>EGFR / wild-type</h2>
          <p className="assay-label">BIOCHEMICAL IC50</p>
          <div className="protocol-row"><span>Target structure</span><strong>1M17 / not validated</strong></div>
          <div className="protocol-row"><span>Library limit</span><strong>{MAX_LIBRARY_COMPOUNDS.toLocaleString()} compounds</strong></div>
          <div className="protocol-row"><span>Prediction confidence</span><strong>Required to proceed</strong></div>
          <div className="protocol-row"><span>ADMET / structure</span><strong>absent, recorded</strong></div>
          <div className="protocol-note">
            <StatusMark ready={false} />
            <p>
              Fixture-trained EGFR inference only. No score is a measured binding affinity. No compound is safe or promising from a model score.
              Abstentions and cautions go to review.
            </p>
          </div>
          <p className="panel-footnote provenance-note">
            <strong>Provenance shown on every prediction view:</strong> {provenanceShort(selectedProvenance)}
          </p>
        </aside>
      </section>

      <section className="panel results-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">SCREENING OUTPUT</div>
            <h2>Results, review, dossier.</h2>
          </div>
          <div className="tab-row">
            {(["results", "review", "dossier", "models"] as Tab[]).map((tab) => (
              <button
                key={tab}
                type="button"
                className={`tab-button ${activeTab === tab ? "active" : ""}`}
                onClick={() => setActiveTab(tab)}
              >
                {tab}
              </button>
            ))}
          </div>
        </div>

        {results && results.rejected.length > 0 ? (
          <p className="notice notice-recorded">
            <strong>
              {results.rejected.length} submitted structure
              {results.rejected.length === 1 ? " was" : "s were"} rejected before prediction
            </strong>{" "}
            and {results.rejected.length === 1 ? "is" : "are"} recorded with
            {results.rejected.length === 1 ? " its" : " their"} reason under{" "}
            <button className="link-button" type="button" onClick={() => setActiveTab("results")}>
              results
            </button>
            . A rejected input is never dropped silently and is never a failed screening.
          </p>
        ) : null}

        {activeTab === "results" ? (
          <ResultsTable results={results} onOpenDossier={(id) => void openDossier(id)} selectedId={dossier?.compound_id} />
        ) : null}
        {activeTab === "review" ? (
          <ReviewTable queue={reviewQueue} onOpenDossier={(id) => void openDossier(id)} selectedId={dossier?.compound_id} />
        ) : null}
        {activeTab === "dossier" ? <DossierView dossier={dossier} /> : null}
        {activeTab === "models" ? <ModelTable models={models} /> : null}
      </section>

      <footer className="footer">
        <span>MOLECULAR INTELLIGENCE &amp; DISCOVERY PLATFORM</span>
        <span>NO MEASURED BINDING AFFINITY / NO SAFETY CLAIM / ABSTENTION FIRST-CLASS</span>
      </footer>
    </main>
  );
}

function ResultsTable({
  results,
  onOpenDossier,
  selectedId,
}: {
  results: ScreeningResults | null;
  onOpenDossier: (id: string) => void;
  selectedId?: string;
}) {
  if (!results) return <EmptyState title="No results yet" detail="Start a screening and wait for a terminal job state." />;
  return (
    <div>
      <p className="panel-footnote provenance-note">
        <strong>Prediction provenance:</strong> {provenanceShort(results.results[0]?.training_provenance ?? "No predicted rows.")}
      </p>
      {results.rejected.length > 0 ? <RejectedList rejected={results.rejected} /> : null}
      {results.results.length === 0 ? (
        <EmptyState title="No predicted rows" detail="All submitted structures were rejected before prediction. See rejected rows above." />
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>compound</th>
                <th>prediction</th>
                <th>abstention</th>
                <th>uncertainty</th>
                <th>AD</th>
                <th>overall</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {results.results.map((row) => (
                <tr key={row.compound_id} className={selectedId === row.compound_id ? "row-selected" : ""}>
                  <td><code>{row.compound_id}</code></td>
                  <td>{predictionValue(row.prediction, row.abstention)}</td>
                  <td><span className={`verdict-pill ${verdictTone(row.abstention.verdict)}`}>{row.abstention.verdict}</span></td>
                  <td>{formatInterval(row.uncertainty)} <small className="muted">cov {row.uncertainty.coverage.toFixed(2)}</small></td>
                  <td>{applicabilityText(row.applicability_domain)}</td>
                  <td><span className={`verdict-pill ${verdictTone(row.overall_verdict)}`}>{row.overall_verdict}</span></td>
                  <td><button className="link-button" type="button" onClick={() => onOpenDossier(row.compound_id)}>dossier</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function RejectedList({ rejected }: { rejected: RejectedCompound[] }) {
  return (
    <div className="warning-box">
      <div className="eyebrow">REJECTED STRUCTURES — never dropped silently</div>
      <ul className="warning-list">
        {rejected.map((row) => (
          <li key={row.compound_id}>
            <span className="warning-stage">pos {row.position} / {row.verdict}</span>
            <span><code>{row.original_smiles}</code> — {row.reason}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ReviewTable({
  queue,
  onOpenDossier,
  selectedId,
}: {
  queue: ReviewQueue | null;
  onOpenDossier: (id: string) => void;
  selectedId?: string;
}) {
  if (!queue) return <EmptyState title="No review queue yet" detail="Review queue loads after a completed screening." />;
  if (queue.candidates.length === 0) return <EmptyState title="Review queue empty" detail="No abstain/caution/review candidates were recorded." />;
  return (
    <div>
      <p className="panel-footnote provenance-note">
        <strong>Prediction provenance:</strong> {provenanceShort(queue.candidates[0]?.training_provenance ?? "No candidates.")}
      </p>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>compound</th>
              <th>verdict</th>
              <th>reasons</th>
              <th>overall</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {queue.candidates.map((row) => (
              <tr key={row.compound_id} className={selectedId === row.compound_id ? "row-selected" : ""}>
                <td><code>{row.compound_id}</code></td>
                <td><span className={`verdict-pill ${verdictTone(row.abstention.verdict)}`}>{row.abstention.verdict}</span></td>
                <td>{row.abstention.reasons.join("; ") || "none recorded"}</td>
                <td><span className={`verdict-pill ${verdictTone(row.overall_verdict)}`}>{row.overall_verdict}</span></td>
                <td><button className="link-button" type="button" onClick={() => onOpenDossier(row.compound_id)}>dossier</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function DossierView({ dossier }: { dossier: Dossier | null }) {
  if (!dossier) return <EmptyState title="No dossier selected" detail="Open a dossier from results or the review queue." />;
  return (
    <div className="dossier-grid">
      <div className="dossier-block">
        <div className="eyebrow">COMPOUND</div>
        <h3><code>{dossier.compound_id}</code></h3>
        <p className="panel-footnote provenance-note"><strong>Training provenance:</strong> {provenanceShort(dossier.training_provenance)}</p>
        <div className="protocol-row"><span>Prediction</span><strong>{predictionValue(dossier.prediction, dossier.abstention)}</strong></div>
        <div className="protocol-row"><span>Abstention verdict</span><strong className={verdictTone(dossier.abstention.verdict)}>{dossier.abstention.verdict}</strong></div>
        <div className="protocol-row"><span>Abstention reasons</span><strong>{dossier.abstention.reasons.join("; ") || "none"}</strong></div>
        <div className="protocol-row"><span>Uncertainty method</span><strong>{dossier.uncertainty.method}</strong></div>
        <div className="protocol-row"><span>Uncertainty interval</span><strong>{formatInterval(dossier.uncertainty)}</strong></div>
        <div className="protocol-row"><span>Coverage</span><strong>{dossier.uncertainty.coverage.toFixed(4)}</strong></div>
        <div className="protocol-row"><span>Applicability domain</span><strong>{applicabilityText(dossier.applicability_domain)}</strong></div>
      </div>
      <div className="dossier-block">
        <div className="eyebrow">AXIS VERDICTS</div>
        <div className="protocol-row"><span>ADMET</span><strong className={verdictTone(dossier.admet)}>{dossier.admet}</strong></div>
        <p className="axis-reason">{dossier.admet_axis_reason ?? "No ADMET axis reason recorded."}</p>
        <div className="protocol-row"><span>Target (EGFR)</span><strong className={verdictTone(dossier.target)}>{dossier.target}</strong></div>
        <div className="protocol-row"><span>Structure</span><strong className={verdictTone(dossier.structure)}>{dossier.structure}</strong></div>
        <p className="axis-reason">{dossier.structure_axis_reason ?? "No structure axis reason recorded."}</p>
        <div className="protocol-row"><span>Overall verdict</span><strong className={verdictTone(dossier.overall_verdict)}>{dossier.overall_verdict}</strong></div>
        <div className="protocol-row"><span>Docking / co-folding score</span><strong>{dossier.docking_score ?? "absent"} / {dossier.cofolding_score ?? "absent"}</strong></div>
        <p className="axis-reason">Absent scores are not measured binding affinities. No safe/promising claim is made.</p>
      </div>
      <div className="dossier-block dossier-trace">
        <div className="eyebrow">TRACEABILITY TUPLE</div>
        <div className="trace-list">
          {traceRows(dossier).map(([key, value]) => (
            <div key={key} className="trace-row"><span>{key}</span><code>{value}</code></div>
          ))}
        </div>
      </div>
    </div>
  );
}

function ModelTable({ models }: { models: ModelAvailability[] }) {
  if (models.length === 0) return <EmptyState title="Registry not loaded" detail="API model registry returned no rows." />;
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead><tr><th>model</th><th>status</th><th>version / reason</th></tr></thead>
        <tbody>
          {models.map((model) => (
            <tr key={model.model}>
              <td><code>{model.model}</code></td>
              <td><span className={`verdict-pill ${model.available ? "tone-ready" : "tone-amber"}`}>{model.available ? "available" : "unavailable"}</span></td>
              <td>{model.available ? model.model_version : model.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function EmptyState({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="empty-state">
      <span className="empty-icon" aria-hidden="true">!</span>
      <strong>{title}</strong>
      <p>{detail}</p>
    </div>
  );
}
