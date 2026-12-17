import { Fragment, useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import { formatPages, ms } from "../format";
import type { CompareResponse, PatientSummary, RetrievalHit, RetrievalResult, Strategy } from "../types";
import { STRATEGIES, STRATEGY_LABELS } from "../types";
import { ErrorNotice } from "./ErrorNotice";

const EXAMPLES = ["cancer stage", "HER2 ER PR biomarker results", "what treatment has the patient already had", "results still pending"];
const STAGES: { key: string; label: string }[] = [
  { key: "bm25", label: "BM25" },
  { key: "vector", label: "Vector" },
  { key: "rrf", label: "RRF" },
  { key: "rerank", label: "Rerank" },
];
const TIMINGS = ["bm25_ms", "vector_ms", "fusion_ms", "rerank_ms", "total_ms"];

interface Props {
  patients: PatientSummary[];
  patientId: string;
  onPatientChange: (id: string) => void;
}

export function RetrievalDebugger({ patients, patientId, onPatientChange }: Props) {
  const [query, setQuery] = useState("cancer stage");
  const [strategy, setStrategy] = useState<Strategy>("hybrid_rerank");
  const [topK, setTopK] = useState(5);
  const [result, setResult] = useState<RetrievalResult | null>(null);
  const [comparison, setComparison] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  // Each request gets a number; a response is shown only if no newer request (or patient switch) happened since.
  const latest = useRef(0);
  useEffect(() => {
    latest.current += 1;
    setResult(null);
    setComparison(null);
    setError(null);
    setBusy(false);
  }, [patientId]);

  async function run(kind: "search" | "compare", q = query) {
    if (!q.trim()) {
      setError(new Error("Enter a query."));
      return;
    }
    const id = ++latest.current;
    setBusy(true);
    setError(null);
    try {
      if (kind === "search") {
        const r = await api.search(patientId, q, strategy, topK);
        if (id !== latest.current) return;
        setResult(r);
        setComparison(null);
      } else {
        const r = await api.compare(patientId, q, topK);
        if (id !== latest.current) return;
        setComparison(r);
        setResult(null);
      }
    } catch (err) {
      if (id === latest.current) setError(err);
    } finally {
      if (id === latest.current) setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void run("search");
  }

  return (
    <div className="stack" style={{ gap: "1rem" }}>
      <section className="card" aria-labelledby="debugger-title">
        <div className="card__head">
          <h2 id="debugger-title">Retrieval debugger</h2>
          <span className="small muted">Every query is filtered to one patient before any index is searched.</span>
        </div>
        <form className="row" style={{ alignItems: "flex-end", gap: "0.75rem" }} onSubmit={onSubmit}>
          <label className="field-label">
            Patient
            <select value={patientId} onChange={(e) => onPatientChange(e.target.value)}>
              {patients.map((p) => (
                <option key={p.patient_id} value={p.patient_id}>
                  {p.patient_id} · {p.label}
                </option>
              ))}
            </select>
          </label>
          <label className="field-label" style={{ flex: "1 1 260px" }}>
            Query
            <input type="search" value={query} maxLength={500} onChange={(e) => setQuery(e.target.value)} />
          </label>
          <label className="field-label">
            Strategy
            <select value={strategy} onChange={(e) => setStrategy(e.target.value as Strategy)}>
              {STRATEGIES.map((s) => (
                <option key={s} value={s}>
                  {STRATEGY_LABELS[s]}
                </option>
              ))}
            </select>
          </label>
          <label className="field-label" style={{ width: "5.5rem" }}>
            Top k
            <input type="number" min={1} max={20} value={topK} onChange={(e) => setTopK(Math.min(20, Math.max(1, Number(e.target.value) || 1)))} />
          </label>
          <button type="submit" className="btn" disabled={busy}>
            Search
          </button>
          <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => void run("compare")}>
            Compare all strategies
          </button>
        </form>
        <div className="row" style={{ marginTop: "0.6rem" }}>
          <span className="tiny muted">Try:</span>
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              type="button"
              className="chip"
              onClick={() => {
                setQuery(ex);
                void run("search", ex);
              }}
            >
              {ex}
            </button>
          ))}
        </div>
      </section>

      {error ? <ErrorNotice error={error} /> : null}
      {result && <SearchResult result={result} busy={busy} />}
      {comparison && <Comparison data={comparison} busy={busy} />}
    </div>
  );
}

function StageCell({ hit, stage }: { hit: RetrievalHit; stage: string }) {
  const s = hit.stages[stage];
  if (!s || s.rank === null) return <td className="stage-cell muted">–</td>;
  return (
    <td className="stage-cell">
      <span className="rank">#{s.rank}</span>
      <span className="score">{s.score === null ? "" : s.score.toFixed(stage === "rrf" ? 4 : 3)}</span>
    </td>
  );
}

function SearchResult({ result, busy }: { result: RetrievalResult; busy: boolean }) {
  const [open, setOpen] = useState<string | null>(null);
  const stages = STAGES.filter((s) => s.key in result.stage_rankings);
  return (
    <section className={busy ? "card loading" : "card"} aria-label="Search results">
      <div className="card__head">
        <h3>
          {STRATEGY_LABELS[result.strategy]} · {result.hits.length} result{result.hits.length === 1 ? "" : "s"}
        </h3>
        <span className="spacer" />
        <span className="tiny muted">
          {result.embedder && `embedder ${result.embedder}`}
          {result.reranker && ` · reranker ${result.reranker}`}
        </span>
      </div>
      <div className="row tiny" style={{ marginBottom: "0.6rem" }} aria-label="Stage timings">
        {TIMINGS.filter((t) => result.timings_ms[t] !== undefined).map((t) => (
          <span key={t} className="health-pill">
            {t.replace("_ms", "")}: {ms(result.timings_ms[t])}
          </span>
        ))}
        <span className="health-pill">blocked cross-patient: {result.blocked_cross_patient}</span>
      </div>
      {result.warnings.map((w) => (
        <p key={w} className="alert alert--warning small" style={{ marginBottom: "0.6rem" }}>
          {w}
        </p>
      ))}
      {result.hits.length === 0 ? (
        <p className="empty">
          {result.no_answer
            ? "No answer: nothing in this patient's records was relevant enough to show. Unrelated passages are withheld rather than ranked."
            : "No passages matched this query for this patient."}
        </p>
      ) : (
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th className="num">Rank</th>
                <th>Passage</th>
                {stages.map((s) => (
                  <th key={s.key} className="num">
                    {s.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.hits.map((h) => (
                <Fragment key={h.chunk.chunk_id}>
                  <tr>
                    <td className="num">{h.rank}</td>
                    <td className="hit-chunk">
                      <div>
                        <strong>{h.chunk.title}</strong> · {h.chunk.section}
                        {h.chunk.date ? ` · ${h.chunk.date}` : ""}
                        {h.pages && h.pages.length > 1 ? ` · pages ${h.pages.join(", ")}` : formatPages(h.chunk.page_start, h.chunk.page_end)}
                        {h.duplicate_chunk_ids && h.duplicate_chunk_ids.length > 0 && (
                          <span className="muted"> · {h.duplicate_chunk_ids.length + 1} identical passages merged</span>
                        )}{" "}
                        {h.chunk.flags.includes("possible_prompt_injection") && <span className="flag">held for review</span>}
                      </div>
                      <div className="tiny muted mono">{h.chunk.chunk_id}</div>
                      <button
                        type="button"
                        className="btn btn--link"
                        aria-expanded={open === h.chunk.chunk_id}
                        onClick={() => setOpen(open === h.chunk.chunk_id ? null : h.chunk.chunk_id)}
                      >
                        {open === h.chunk.chunk_id ? "Hide text" : "Show text"}
                      </button>
                    </td>
                    {stages.map((s) => (
                      <StageCell key={s.key} hit={h} stage={s.key} />
                    ))}
                  </tr>
                  {open === h.chunk.chunk_id && (
                    <tr>
                      <td />
                      <td colSpan={stages.length + 1}>
                        <pre className="quote-box">{h.chunk.text}</pre>
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="tiny muted" style={{ marginTop: "0.5rem" }}>
        Stage columns show where each passage ranked in that stage (and its score). RRF fuses the BM25 and vector ranks; the reranker reorders the
        fused candidates. Passages are retrieval candidates ranked by relevance to the query, not confirmed facts: the intake view applies its
        extraction rules and citations on top of them.
      </p>
    </section>
  );
}

function Comparison({ data, busy }: { data: CompareResponse; busy: boolean }) {
  const counts = new Map<string, number>();
  for (const s of STRATEGIES) for (const h of data.results[s]?.hits ?? []) counts.set(h.chunk.chunk_id, (counts.get(h.chunk.chunk_id) ?? 0) + 1);
  return (
    <section className={busy ? "card loading" : "card"} aria-label="Strategy comparison">
      <div className="card__head">
        <h3>Same query, four strategies</h3>
        <span className="small muted">“{data.query}”</span>
      </div>
      <div className="compare-grid">
        {STRATEGIES.map((s) => {
          const r = data.results[s];
          if (!r) return null;
          return (
            <div key={s} className="card" style={{ boxShadow: "none" }} data-testid={`compare-${s}`}>
              <div className="card__head" style={{ marginBottom: "0.4rem" }}>
                <h4>{STRATEGY_LABELS[s]}</h4>
                <span className="spacer" />
                <span className="tiny muted">{ms(r.timings_ms.total_ms)}</span>
              </div>
              {r.hits.length === 0 ? (
                <p className="tiny muted">No results</p>
              ) : (
                <ol className="compare-list">
                  {r.hits.map((h) => (
                    <li key={h.chunk.chunk_id}>
                      <span className="mono tiny">#{h.rank}</span>
                      <span>
                        {h.chunk.title} · {h.chunk.section}
                        <span className="tiny muted"> · in {counts.get(h.chunk.chunk_id)}/4 lists</span>
                      </span>
                    </li>
                  ))}
                </ol>
              )}
              {r.warnings.map((w) => (
                <p key={w} className="tiny muted">
                  {w}
                </p>
              ))}
            </div>
          );
        })}
      </div>
    </section>
  );
}
