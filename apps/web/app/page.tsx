type ModelAvailability = {
  model: string;
  model_version: string;
  available: boolean;
  reason: string;
};

type ServiceStatus = {
  ok: boolean;
  detail: string;
};

type ModelInventory = {
  status: ServiceStatus;
  models: ModelAvailability[];
};

export const dynamic = "force-dynamic";

async function loadInventory(): Promise<ModelInventory> {
  // Read at request time in the standalone server, never frozen into the build.
  const apiBaseUrl = process.env.API_BASE_URL ?? "http://localhost:8000";
  try {
    const response = await fetch(`${apiBaseUrl}/api/v1/models`, { cache: "no-store" });
    if (!response.ok) {
      return {
        status: { ok: false, detail: `Model registry returned HTTP ${response.status}.` },
        models: [],
      };
    }

    const payload = (await response.json()) as { models?: ModelAvailability[] };
    if (!Array.isArray(payload.models)) {
      return { status: { ok: false, detail: "Model registry response was invalid." }, models: [] };
    }

    return { status: { ok: true, detail: "Connected to the live model registry." }, models: payload.models };
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Unknown connection error.";
    return {
      status: { ok: false, detail: `Discovery API is unavailable: ${detail}` },
      models: [],
    };
  }
}

function StatusMark({ ready }: { ready: boolean }) {
  return <span className={`status-mark ${ready ? "status-ready" : "status-blocked"}`} aria-hidden="true" />;
}

export default async function Page() {
  const inventory = await loadInventory();
  const availableCount = inventory.models.filter((model) => model.available).length;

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
              A readiness view of the EGFR discovery stack. Scores and recommendations stay
              hidden until their data, models and validation gates are real.
            </p>
          </div>
          <div className="workflow-state">
            <StatusMark ready={false} />
            <div>
              <span className="state-label">CAMPAIGN WORKFLOW</span>
              <strong>Not enabled</strong>
              <small>Execution services and verified inputs are missing.</small>
            </div>
          </div>
        </div>
      </section>

      <section className="status-grid" aria-label="Platform readiness">
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={inventory.status.ok} /> API</div>
          <strong>{inventory.status.ok ? "Connected" : "Unavailable"}</strong>
          <p>{inventory.status.detail}</p>
        </article>
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={false} /> INFERENCE</div>
          <strong>Fixture-trained wiring</strong>
          <p>Synthetic EGFR ladder inference is demonstrative only; frontier models and validated weights remain unavailable.</p>
        </article>
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={false} /> STRUCTURE PIPELINE</div>
          <strong>Blocked</strong>
          <p>1M17 assets, docking tools and GPU workers have not passed local readiness checks.</p>
        </article>
        <article className="status-card">
          <div className="card-kicker"><StatusMark ready={inventory.status.ok} /> RESULTS STORAGE</div>
          <strong>SQLite persisted</strong>
          <p>Libraries, jobs, dossiers and review queues are stored through the API; external broker workers remain absent.</p>
        </article>
      </section>

      <section className="content-grid">
        <article className="panel model-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">MODEL REGISTRY</div>
              <h2>Availability, not assumption.</h2>
            </div>
            <span className="count-pill">{availableCount} / {inventory.models.length} ready</span>
          </div>
          {inventory.models.length > 0 ? (
            <ul className="model-list">
              {inventory.models.map((model) => (
                <li key={model.model}>
                  <StatusMark ready={model.available} />
                  <div className="model-copy">
                    <strong>{model.model}</strong>
                    <small>{model.available ? model.model_version : model.reason}</small>
                  </div>
                  <span className={`model-state ${model.available ? "text-ready" : "text-blocked"}`}>
                    {model.available ? "AVAILABLE" : "UNAVAILABLE"}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="empty-state">
              <span className="empty-icon" aria-hidden="true">!</span>
              <strong>Registry not loaded</strong>
              <p>{inventory.status.detail}</p>
            </div>
          )}
          <p className="panel-footnote">
            Availability means the declared runtime and artifacts were probed. It is not a
            performance result or a biological recommendation.
          </p>
        </article>

        <aside className="panel campaign-panel">
          <div className="eyebrow">CAMPAIGN PROTOCOL</div>
          <h2>EGFR / wild-type</h2>
          <p className="assay-label">BIOCHEMICAL IC50</p>
          <div className="protocol-row"><span>Target structure</span><strong>1M17 / not validated</strong></div>
          <div className="protocol-row"><span>Library limit</span><strong>10,000 compounds</strong></div>
          <div className="protocol-row"><span>Prediction confidence</span><strong>Required to proceed</strong></div>
          <div className="protocol-note">
            <StatusMark ready={false} />
            <p>
              No campaign can start yet. The available fixture is a small synthetic demonstration,
              not a 10,000-compound experimental library.
            </p>
          </div>
          <button className="start-button" type="button" disabled>
            Start screening <span aria-hidden="true">→</span>
          </button>
          <p className="button-caption">Unlocks after verified data, inference and worker readiness.</p>
        </aside>
      </section>

      <footer className="footer">
        <span>MOLECULAR INTELLIGENCE &amp; DISCOVERY PLATFORM</span>
        <span>NO MEASURED RESULT / NO RECOMMENDATION</span>
      </footer>
    </main>
  );
}
