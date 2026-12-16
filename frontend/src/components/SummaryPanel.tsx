import { useEffect, useState } from "react";
import { api } from "../api";
import { humanize, ms } from "../format";
import type { GeneratedSummary, Strategy } from "../types";
import { ErrorNotice } from "./ErrorNotice";

const MODE_TEXT: Record<GeneratedSummary["generation_mode"], { title: string; tone: "info" | "warning" }> = {
  deterministic_offline: { title: "Offline mode: deterministic summary, no language model called", tone: "info" },
  llm: { title: "Language-model summary, checked by guardrails", tone: "info" },
  deterministic_fallback: { title: "Fallback: deterministic summary shown instead of the model's output", tone: "warning" },
};

interface Props {
  patientId: string;
  strategy: Strategy;
  version: number;
  llmAvailable: boolean;
}

export function SummaryPanel({ patientId, strategy, version, llmAvailable }: Props) {
  const [mode, setMode] = useState<"offline" | "llm">("offline");
  const [summary, setSummary] = useState<GeneratedSummary | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .summary(patientId, mode, strategy)
      .then((s) => !cancelled && setSummary(s))
      .catch((e) => !cancelled && setError(e))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [patientId, mode, strategy, version, reload]);

  const info = summary ? MODE_TEXT[summary.generation_mode] : null;

  return (
    <section className="card" aria-labelledby="summary-title">
      <div className="card__head">
        <h2 id="summary-title">Intake summary</h2>
        <span className="spacer" />
        <div className="segmented" role="group" aria-label="Generation mode">
          <button type="button" aria-pressed={mode === "offline"} onClick={() => setMode("offline")}>
            Offline
          </button>
          <button type="button" aria-pressed={mode === "llm"} onClick={() => setMode("llm")}>
            LLM{llmAvailable ? "" : " (not configured)"}
          </button>
        </div>
      </div>
      {error ? <ErrorNotice error={error} onRetry={() => setReload((n) => n + 1)} /> : null}
      {summary && info && (
        <div className={loading ? "stack loading" : "stack"}>
          <div className={`alert alert--${info.tone}`} data-testid="generation-mode">
            <div className="alert__title">{info.title}</div>
            <p className="tiny">
              Provider: {summary.provider}
              {summary.model ? ` · model ${summary.model}` : ""}
              {summary.fallback_reason ? ` · reason: ${summary.fallback_reason}` : ""}
              {summary.cached ? " · served from cache" : ""} · {ms(summary.latency_ms)}
            </p>
            {summary.note && <p className="tiny muted">{summary.note}</p>}
          </div>
          <ul className="value-list">
            {summary.statements.map((s) => (
              <li key={s.field} className="value-item">
                <div className="tiny muted">
                  {humanize(s.field)} · {s.origin === "llm" ? "model-written, verified" : "deterministic"}
                </div>
                <div className="small">{s.text}</div>
                {s.citations.length > 0 && <div className="tiny muted mono">cites {s.citations.join(", ")}</div>}
              </li>
            ))}
          </ul>
          <details>
            <summary className="small">
              Guardrails: {summary.guardrails.accepted} accepted, {summary.guardrails.rejected.length} rejected, {summary.guardrails.backfilled} filled
              deterministically
            </summary>
            {summary.guardrails.rejected.length === 0 ? (
              <p className="tiny muted" style={{ marginTop: "0.4rem" }}>
                Nothing was rejected.
              </p>
            ) : (
              <ul className="small">
                {summary.guardrails.rejected.map((r, i) => (
                  <li key={i}>
                    <strong>{r.field ?? r.kind}:</strong> “{r.text}” <code>{r.reasons.join(", ")}</code>
                  </li>
                ))}
              </ul>
            )}
          </details>
        </div>
      )}
    </section>
  );
}
