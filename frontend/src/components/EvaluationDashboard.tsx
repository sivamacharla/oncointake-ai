import { useCallback, useEffect, useState } from "react";
import { ApiError, api, evaluationFileUrl, waitForJob } from "../api";
import { PUBLIC_DEMO } from "../demo";
import { fmt3, humanize, ms, pct } from "../format";
import type { EvaluationResults, Job, Strategy } from "../types";
import { STRATEGIES, STRATEGY_LABELS } from "../types";
import { BarList, niceTicks, type BarRow } from "./BarList";
import { ErrorNotice } from "./ErrorNotice";

const RATIO_TICKS = [0, 0.25, 0.5, 0.75, 1];

/** Plain-language findings derived from the loaded numbers, so the text can never disagree with the data. */
export function deriveFindings(r: EvaluationResults): string[] {
  const k = r.metadata.k;
  const strategies = STRATEGIES.filter((s) => r.retrieval[s]);
  const out: string[] = [];
  const bestNdcg = Math.max(...strategies.map((s) => r.retrieval[s].ndcg_at_k));
  const leaders = strategies.filter((s) => r.retrieval[s].ndcg_at_k === bestNdcg);
  const fastest = strategies.reduce((a, b) => (r.retrieval[b].latency_ms_p50 < r.retrieval[a].latency_ms_p50 ? b : a));
  out.push(
    `Highest nDCG@${k}: ${leaders.map((s) => STRATEGY_LABELS[s]).join(", ")} (${fmt3(bestNdcg)}), median query latency ${ms(
      r.retrieval[leaders[0]!].latency_ms_p50,
    )}. Fastest: ${STRATEGY_LABELS[fastest]} at ${ms(r.retrieval[fastest].latency_ms_p50)} with nDCG@${k} ${fmt3(r.retrieval[fastest].ndcg_at_k)}.`,
  );
  const leaks = strategies.reduce((n, s) => n + r.retrieval[s].cross_patient_hits + r.retrieval[s].leakage_probe_hits, 0);
  out.push(
    leaks === 0
      ? `No result from another patient appeared in any strategy, including ${r.retrieval[strategies[0]!].leakage_probe_queries} queries written to match other patients' records.`
      : `${leaks} cross-patient result(s) were observed. Investigate before using these results.`,
  );
  for (const s of strategies) {
    const mism = r.intake_mismatches[s]?.mismatches ?? [];
    if (mism.length) {
      out.push(
        `${STRATEGY_LABELS[s]} intake made ${mism.length} field-status error(s): ${mism
          .map((m) => `${m.patient_id} ${humanize(m.field).toLowerCase()} expected ${m.expected}, got ${m.predicted}`)
          .join("; ")}.`,
      );
    }
  }
  const g = r.guardrails;
  out.push(
    `Guardrails rejected ${g.rejection.tp} of ${g.rejection.tp + g.rejection.fn} bad simulated outputs (recall ${pct(g.rejection.recall)}) with ${g.rejection.fp} false rejection(s). Missed: ${
      g.missed.map((m) => m.id).join(", ") || "none"
    }.`,
  );
  return out;
}

export function EvaluationDashboard() {
  const [results, setResults] = useState<EvaluationResults | null>(null);
  const [missing, setMissing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [job, setJob] = useState<Job | null>(null);

  const load = useCallback(async () => {
    setError(null);
    try {
      setResults(await api.evaluationResults());
      setMissing(false);
    } catch (err) {
      if (err instanceof ApiError && err.code === "no_evaluation_results") setMissing(true);
      else setError(err);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function run() {
    setError(null);
    try {
      const started = await api.runEvaluation();
      setJob(started);
      const final = await waitForJob(started.job_id, setJob, 800);
      if (final.status === "completed") await load();
    } catch (err) {
      setError(err);
    }
  }

  const running = job?.status === "queued" || job?.status === "running";

  return (
    <div className="stack" style={{ gap: "1rem" }}>
      <section className="card">
        <div className="card__head">
          <h2>Evaluation</h2>
          <span className="spacer" />
          {!PUBLIC_DEMO && (
            <button type="button" className="btn" onClick={run} disabled={running}>
              {running ? "Running…" : "Run evaluation"}
            </button>
          )}
        </div>
        <p className="small muted">
          Measured on the labelled synthetic set in <code>backend/data/eval/</code>. Small dataset: treat differences between strategies as indicative,
          not significant.
        </p>
        {job && (
          <div className="stack" style={{ marginTop: "0.6rem", gap: "0.3rem" }} aria-live="polite">
            <div className="progress" role="progressbar" aria-label="Evaluation progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={job.progress}>
              <div className="progress__fill" style={{ width: `${job.progress}%` }} />
            </div>
            <span className="tiny muted">
              {job.status === "failed" ? `Failed: ${job.error?.message ?? "unknown error"}` : `${humanize(job.stage)} · ${job.progress}%`}
            </span>
          </div>
        )}
      </section>

      {error ? <ErrorNotice error={error} onRetry={() => void load()} /> : null}
      {missing && !results && <p className="card empty">No evaluation results yet. Run the evaluation to measure every strategy.</p>}
      {results && <ResultsView r={results} />}
    </div>
  );
}

function ResultsView({ r }: { r: EvaluationResults }) {
  const strategies = STRATEGIES.filter((s) => r.retrieval[s]);
  const k = r.metadata.k;
  const ratioRows = (metric: "ndcg_at_k" | "mrr" | "recall_at_k" | "precision_at_k"): BarRow[] =>
    strategies.map((s) => ({ key: s, label: STRATEGY_LABELS[s], value: r.retrieval[s][metric], display: fmt3(r.retrieval[s][metric]) }));
  const lat = niceTicks(Math.max(...strategies.map((s) => r.retrieval[s].latency_ms_p50)));
  const intakeLat = niceTicks(Math.max(...strategies.map((s) => r.intake[s]?.intake_latency_ms_mean ?? 0)));
  const minCitation = Math.min(...strategies.map((s) => r.intake[s]?.citation_accuracy ?? 0));
  const leaks = strategies.reduce((n, s) => n + r.retrieval[s].cross_patient_hits + r.retrieval[s].leakage_probe_hits, 0);
  const g = r.guardrails;

  return (
    <>
      <section className="card stat-row" aria-label="Headline numbers">
        <div className="stat">
          <span className="stat__label">Labelled retrieval queries</span>
          <span className="stat__value">{r.metadata.dataset.retrieval_queries}</span>
          <span className="stat__note">
            {r.metadata.dataset.patients} synthetic patients · k = {k}
          </span>
        </div>
        <div className="stat">
          <span className="stat__label">Cross-patient results</span>
          <span className="stat__value">{leaks}</span>
          <span className="stat__note">all strategies, plus leakage probes</span>
        </div>
        <div className="stat">
          <span className="stat__label">Citation accuracy (lowest strategy)</span>
          <span className="stat__value">{pct(minCitation, 1)}</span>
          <span className="stat__note">quotes verified against the cited passage</span>
        </div>
        <div className="stat">
          <span className="stat__label">Guardrail rejection recall</span>
          <span className="stat__value">{pct(g.rejection.recall, 1)}</span>
          <span className="stat__note">
            precision {pct(g.rejection.precision, 1)} · {g.cases} simulated outputs
          </span>
        </div>
      </section>

      <section className="card" aria-labelledby="findings-title">
        <h3 id="findings-title" style={{ marginBottom: "0.5rem" }}>
          What the numbers say
        </h3>
        <ul className="findings">
          {deriveFindings(r).map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
        <p className="tiny muted" style={{ marginTop: "0.6rem" }}>
          Embedder {r.metadata.embedder.name} · reranker {r.metadata.reranker.available ? r.metadata.reranker.name : "none"} · generated{" "}
          {new Date(r.metadata.generated_at).toLocaleString()} on {r.metadata.environment.platform} ({r.metadata.environment.cpu_count} CPUs)
        </p>
      </section>

      <section className="card" aria-labelledby="ranking-title">
        <h3 id="ranking-title" style={{ marginBottom: "0.75rem" }}>
          Retrieval quality by strategy
        </h3>
        <div className="chart-grid">
          <BarList title={`nDCG@${k}`} rows={ratioRows("ndcg_at_k")} max={1} ticks={RATIO_TICKS} />
          <BarList title="MRR" rows={ratioRows("mrr")} max={1} ticks={RATIO_TICKS} />
          <BarList title={`Recall@${k}`} rows={ratioRows("recall_at_k")} max={1} ticks={RATIO_TICKS} />
          <BarList title={`Precision@${k}`} rows={ratioRows("precision_at_k")} max={1} ticks={RATIO_TICKS} />
        </div>
        <p className="tiny muted" style={{ marginTop: "0.6rem" }}>
          Precision@{k} is capped by the labels: most queries have one or two relevant sections, so a perfect ranking still scores below 1.
        </p>
      </section>

      <section className="card" aria-labelledby="latency-title">
        <h3 id="latency-title" style={{ marginBottom: "0.75rem" }}>
          Latency (CPU, this machine)
        </h3>
        <div className="chart-grid">
          <BarList
            title="Median retrieval latency per query"
            rows={strategies.map((s) => ({
              key: s,
              label: STRATEGY_LABELS[s],
              value: r.retrieval[s].latency_ms_p50,
              display: ms(r.retrieval[s].latency_ms_p50),
              details: [`p95 ${ms(r.retrieval[s].latency_ms_p95)}`, `mean ${ms(r.retrieval[s].latency_ms_mean)}`],
            }))}
            max={lat.max}
            ticks={lat.ticks}
            tickFormat={(v) => `${v}`}
          />
          <BarList
            title="Mean full-intake build time (6 fields, uncached)"
            rows={strategies.map((s) => ({
              key: s,
              label: STRATEGY_LABELS[s],
              value: r.intake[s]?.intake_latency_ms_mean ?? 0,
              display: ms(r.intake[s]?.intake_latency_ms_mean),
              details: [`p95 ${ms(r.intake[s]?.intake_latency_ms_p95)}`],
            }))}
            max={intakeLat.max}
            ticks={intakeLat.ticks}
            tickFormat={(v) => `${v}`}
          />
        </div>
        <p className="tiny muted" style={{ marginTop: "0.6rem" }}>
          Axis in milliseconds.
        </p>
      </section>

      <section className="card" aria-labelledby="retrieval-table-title">
        <h3 id="retrieval-table-title" style={{ marginBottom: "0.5rem" }}>
          Retrieval metrics (table view)
        </h3>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="num">P@{k}</th>
                <th className="num">R@{k}</th>
                <th className="num">MRR</th>
                <th className="num">nDCG@{k}</th>
                <th className="num">Hit@1</th>
                <th className="num">p50</th>
                <th className="num">p95</th>
                <th className="num">Leakage</th>
              </tr>
            </thead>
            <tbody>
              {strategies.map((s) => {
                const m = r.retrieval[s];
                return (
                  <tr key={s}>
                    <td>{STRATEGY_LABELS[s]}</td>
                    <td className="num">{fmt3(m.precision_at_k)}</td>
                    <td className="num">{fmt3(m.recall_at_k)}</td>
                    <td className="num">{fmt3(m.mrr)}</td>
                    <td className="num">{fmt3(m.ndcg_at_k)}</td>
                    <td className="num">{fmt3(m.hit_rate_at_1)}</td>
                    <td className="num">{ms(m.latency_ms_p50)}</td>
                    <td className="num">{ms(m.latency_ms_p95)}</td>
                    <td className="num">{m.cross_patient_hits + m.leakage_probe_hits}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <QueryTypeTable r={r} strategies={strategies} />
      </section>

      <section className="card" aria-labelledby="intake-table-title">
        <h3 id="intake-table-title" style={{ marginBottom: "0.5rem" }}>
          Intake accuracy
        </h3>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="num">Status acc.</th>
                <th className="num">Missing P / R</th>
                <th className="num">Pending F1</th>
                <th className="num">Conflict acc.</th>
                <th className="num">Stage value</th>
                <th className="num">Citations</th>
                <th className="num">Unsupported</th>
                <th className="num">Build time</th>
              </tr>
            </thead>
            <tbody>
              {strategies.map((s) => {
                const m = r.intake[s];
                if (!m) return null;
                return (
                  <tr key={s}>
                    <td>{STRATEGY_LABELS[s]}</td>
                    <td className="num">{fmt3(m.field_status_accuracy)}</td>
                    <td className="num">
                      {fmt3(m.missing_detection.precision)} / {fmt3(m.missing_detection.recall)}
                    </td>
                    <td className="num">{fmt3(m.pending_detection.f1)}</td>
                    <td className="num">{fmt3(m.conflict_detection.accuracy)}</td>
                    <td className="num">{fmt3(m.stage_value_accuracy)}</td>
                    <td className="num">
                      {fmt3(m.citation_accuracy)} <span className="muted">({m.citations_checked})</span>
                    </td>
                    <td className="num">{fmt3(m.deterministic_unsupported_claim_rate)}</td>
                    <td className="num">{ms(m.intake_latency_ms_mean)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="tiny muted" style={{ marginTop: "0.5rem" }}>
          Unsupported-claim rate is for the deterministic summary. It is 0 by construction because every statement is assembled from quoted record text.
          Measuring a live model would need an API key; none was used for these results.
        </p>
      </section>

      <section className="card" aria-labelledby="guardrail-title">
        <h3 id="guardrail-title" style={{ marginBottom: "0.5rem" }}>
          Guardrails on simulated model outputs
        </h3>
        <div className="table-wrap">
          <table className="data">
            <caption>
              Rejected bad outputs: {g.rejection.tp} · missed bad outputs: {g.rejection.fn} · false rejections: {g.rejection.fp} · correctly accepted:{" "}
              {g.rejection.tn}
            </caption>
            <thead>
              <tr>
                <th>Category</th>
                <th className="num">Cases</th>
                <th className="num">Handled correctly</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(g.by_category).map(([cat, v]) => (
                <tr key={cat}>
                  <td>{humanize(cat)}</td>
                  <td className="num">{v.cases}</td>
                  <td className="num">{v.correct}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {g.missed.length > 0 && (
          <p className="small" style={{ marginTop: "0.5rem" }}>
            Missed: {g.missed.map((m) => `${m.id} (${humanize(m.category).toLowerCase()})`).join(", ")}. These are the deliberately hard cases a lexical
            checker cannot catch, kept in the set so the limit is visible.
          </p>
        )}
      </section>

      <section className="card row small">
        <span>Download:</span>
        <a href={evaluationFileUrl("retrieval.csv")}>retrieval_metrics.csv</a>
        <a href={evaluationFileUrl("intake.csv")}>intake_metrics.csv</a>
        <a href={evaluationFileUrl("per_query.csv")}>per_query.csv</a>
        <a href={evaluationFileUrl("results.json")}>results.json</a>
      </section>
    </>
  );
}

function QueryTypeTable({ r, strategies }: { r: EvaluationResults; strategies: Strategy[] }) {
  const types = Object.keys(r.retrieval[strategies[0]!]?.by_query_type ?? {});
  return (
    <div className="table-wrap" style={{ marginTop: "0.9rem" }}>
      <table className="data">
        <caption>MRR by query type (query count in brackets)</caption>
        <thead>
          <tr>
            <th>Strategy</th>
            {types.map((t) => (
              <th key={t} className="num">
                {humanize(t)} ({r.retrieval[strategies[0]!]!.by_query_type[t]!.queries})
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {strategies.map((s) => (
            <tr key={s}>
              <td>{STRATEGY_LABELS[s]}</td>
              {types.map((t) => (
                <td key={t} className="num">
                  {fmt3(r.retrieval[s].by_query_type[t]?.mrr)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
