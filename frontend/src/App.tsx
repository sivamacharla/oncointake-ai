import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { ErrorNotice } from "./components/ErrorNotice";
import { EvaluationDashboard } from "./components/EvaluationDashboard";
import { IntakePanel } from "./components/IntakePanel";
import { RetrievalDebugger } from "./components/RetrievalDebugger";
import { UploadPanel } from "./components/UploadPanel";
import { PUBLIC_DEMO } from "./demo";
import { humanize } from "./format";
import type { AppConfig, DocumentRecord, Health, PatientSummary } from "./types";

type Tab = "intake" | "retrieval" | "evaluation";
const TABS: { id: Tab; label: string }[] = [
  { id: "intake", label: "Patient intake" },
  { id: "retrieval", label: "Retrieval debugger" },
  { id: "evaluation", label: "Evaluation" },
];

function tabFromHash(): Tab {
  const id = window.location.hash.replace(/^#/, "");
  return TABS.some((t) => t.id === id) ? (id as Tab) : "intake";
}

export default function App() {
  const [tab, setTabState] = useState<Tab>(tabFromHash);
  const setTab = (next: Tab) => {
    setTabState(next);
    window.history.replaceState(null, "", `#${next}`); // deep link: /#evaluation, /#retrieval
  };
  const [health, setHealth] = useState<Health | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [patients, setPatients] = useState<PatientSummary[]>([]);
  const [patientId, setPatientId] = useState<string>("");
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [version, setVersion] = useState(0);
  const [bootError, setBootError] = useState<unknown>(null);
  const [boot, setBoot] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setBootError(null);
    Promise.all([api.health(), api.config(), api.patients()])
      .then(([h, c, p]) => {
        if (cancelled) return;
        setHealth(h);
        setConfig(c);
        setPatients(p);
        setPatientId((current) => current || p[0]?.patient_id || "");
      })
      .catch((e) => !cancelled && setBootError(e));
    return () => {
      cancelled = true;
    };
  }, [boot]);

  useEffect(() => {
    if (!patientId) return;
    let cancelled = false;
    api
      .documents(patientId)
      .then((d) => !cancelled && setDocuments(d))
      .catch(() => !cancelled && setDocuments([]));
    return () => {
      cancelled = true;
    };
  }, [patientId, version]);

  const refresh = useCallback(() => {
    setVersion((v) => v + 1);
    api.patients().then(setPatients).catch(() => undefined);
    api.health().then(setHealth).catch(() => undefined);
  }, []);

  const patient = patients.find((p) => p.patient_id === patientId);

  return (
    <>
      <header className="app-header">
        <div className="app-header__inner">
          <div className="brand">
            <div className="brand__mark" aria-hidden>
              +
            </div>
            <div>
              <div className="brand__name">OncoIntake AI</div>
              <div className="brand__tag">Evidence-grounded intake · synthetic-data demo</div>
            </div>
          </div>
          <nav className="tabs" role="tablist" aria-label="Sections">
            {TABS.map((t) => (
              <button key={t.id} role="tab" className="tab" aria-selected={tab === t.id} aria-controls={`panel-${t.id}`} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </nav>
          <span className="spacer" />
          {health && <HealthPill health={health} />}
        </div>
      </header>
      <div className="demo-banner" role="note">
        <div className="demo-banner__inner">
          <strong>Independent demo.</strong>
          <span>
            Every record here is synthetic and fictional. This is a portfolio prototype, not affiliated with any healthcare organisation. It is not medical
            advice, does not diagnose or recommend treatment, is not clinically validated, and makes no HIPAA compliance claim.
            {PUBLIC_DEMO && " On this small public host no language model runs, and search uses a simple hashing embedder without a reranker. The Evaluation tab shows results measured with the full models. Uploads and corrections are off."}
          </span>
        </div>
      </div>

      <main>
        {bootError ? (
          <ErrorNotice error={bootError} onRetry={() => setBoot((n) => n + 1)} />
        ) : !config || !patient ? (
          <p className="empty">Loading…</p>
        ) : (
          <>
            <div id="panel-intake" role="tabpanel" hidden={tab !== "intake"}>
              {tab === "intake" && (
                <div className="layout-intake">
                  <aside className="sidebar">
                    <section className="card" aria-labelledby="patients-title">
                      <div className="card__head">
                        <h2 id="patients-title">Patients</h2>
                        <span className="tiny muted">synthetic</span>
                      </div>
                      <ul className="patient-list">
                        {patients.map((p) => (
                          <li key={p.patient_id}>
                            <button type="button" className="patient-btn" aria-current={p.patient_id === patientId} onClick={() => setPatientId(p.patient_id)}>
                              <div className="patient-btn__id">{p.patient_id}</div>
                              <div className="patient-btn__label">
                                {p.label} · {p.document_count} records
                              </div>
                            </button>
                          </li>
                        ))}
                      </ul>
                    </section>
                    {!PUBLIC_DEMO && <UploadPanel key={patientId} patientId={patientId} maxBytes={config.max_upload_bytes} onIngested={refresh} />}
                    <section className="card" aria-labelledby="docs-title">
                      <div className="card__head">
                        <h2 id="docs-title">Records on file</h2>
                      </div>
                      <ul className="doc-list">
                        {documents.map((d) => (
                          <li key={d.doc_id}>
                            <span className="doc-format">{d.format}</span>
                            <span>
                              {d.title}
                              <span className="muted">
                                {" "}
                                · {d.date ?? "undated"}
                                {d.pages ? ` · ${d.pages}p` : ""}
                                {d.source === "upload" ? " · uploaded" : d.source === "restored" ? " · uploaded (restored)" : ""}
                              </span>
                              {d.patient_id_verified === false && (
                                <span className="flag" title="The document did not state a patient ID; it was assigned to this patient by the uploader.">
                                  {" "}
                                  ID not stated
                                </span>
                              )}
                              {d.flags.length > 0 && <span className="flag"> review</span>}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </section>
                  </aside>
                  <IntakePanel patient={patient} version={version} llmAvailable={config.llm_available} onChanged={refresh} />
                </div>
              )}
            </div>
            <div id="panel-retrieval" role="tabpanel" hidden={tab !== "retrieval"}>
              {tab === "retrieval" && <RetrievalDebugger patients={patients} patientId={patientId} onPatientChange={setPatientId} />}
            </div>
            <div id="panel-evaluation" role="tabpanel" hidden={tab !== "evaluation"}>
              {tab === "evaluation" && <EvaluationDashboard />}
            </div>
          </>
        )}
      </main>
      <footer className="app-footer">OncoIntake AI · independent portfolio demonstration · synthetic data only</footer>
    </>
  );
}

function HealthPill({ health }: { health: Health }) {
  const c = health.components;
  const ok = health.status === "ok";
  const label = `API ${ok ? "healthy" : PUBLIC_DEMO && c.vector_store.ok ? "running" : "degraded"} · ${c.embedder.name.split("/").pop()} · ${c.reranker.available ? "reranker on" : "no reranker"} · LLM ${
    c.llm.configured ? (c.llm.model ?? "on") : "offline"
  }`;
  return (
    <span className="health-pill" title={health.warnings.join("\n") || humanize(health.status)}>
      <span className="dot" style={{ background: ok || (PUBLIC_DEMO && c.vector_store.ok) ? "var(--good)" : "var(--warning)" }} aria-hidden />
      {label}
    </span>
  );
}
