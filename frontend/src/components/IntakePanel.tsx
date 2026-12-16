import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { humanize, ms } from "../format";
import type { FieldName, IntakeResult, PatientSummary, Strategy } from "../types";
import { STRATEGIES, STRATEGY_LABELS } from "../types";
import { ExpandableCitations } from "./Citations";
import { ErrorNotice } from "./ErrorNotice";
import { FieldCard } from "./FieldCard";
import { StatusIcon } from "./StatusBadge";
import { SummaryPanel } from "./SummaryPanel";

interface Props {
  patient: PatientSummary;
  version: number;
  llmAvailable: boolean;
  onChanged: () => void;
}

export function IntakePanel({ patient, version, llmAvailable, onChanged }: Props) {
  const [strategy, setStrategy] = useState<Strategy>("hybrid_rerank");
  const [intake, setIntake] = useState<IntakeResult | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [reload, setReload] = useState(0);
  const patientId = patient.patient_id;

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .intake(patientId, strategy)
      .then((r) => !cancelled && setIntake(r))
      .catch((e) => !cancelled && setError(e))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [patientId, strategy, version, reload]);

  const saveCorrection = useCallback(
    async (field: FieldName, value: string, note: string) => {
      setIntake(await api.setCorrection(patientId, field, value, note));
      onChanged();
    },
    [patientId, onChanged],
  );
  const clearCorrection = useCallback(
    async (field: FieldName) => {
      setIntake(await api.clearCorrection(patientId, field));
      onChanged();
    },
    [patientId, onChanged],
  );

  const shown = intake && intake.patient_id === patientId ? intake : null;
  const { resolved = 0, total = 0 } = shown?.completeness ?? {};

  return (
    <div className="stack" style={{ gap: "1rem" }}>
      <section className="card intake-head" aria-labelledby="intake-title">
        <div className="stack" style={{ gap: "0.25rem", flex: "1 1 320px" }}>
          <h2 id="intake-title">
            {patient.patient_id} · {patient.label}
          </h2>
          <p className="small muted">{patient.scenario}</p>
        </div>
        <label className="field-label">
          Retrieval strategy
          <select value={strategy} onChange={(e) => setStrategy(e.target.value as Strategy)}>
            {STRATEGIES.map((s) => (
              <option key={s} value={s}>
                {STRATEGY_LABELS[s]}
              </option>
            ))}
          </select>
        </label>
        {shown && (
          <div className="meter">
            <span className="small">
              <strong>
                {resolved} of {total}
              </strong>{" "}
              fields resolved
            </span>
            <div className="meter__track" role="meter" aria-label="Fields resolved" aria-valuemin={0} aria-valuemax={total} aria-valuenow={resolved}>
              <div className="meter__fill" style={{ width: `${total ? (resolved / total) * 100 : 0}%` }} />
            </div>
            <span className="tiny muted">
              Built in {ms(shown.timings_ms.total_ms)} · knowledge v{shown.knowledge_version}
            </span>
          </div>
        )}
      </section>

      {error ? <ErrorNotice error={error} onRetry={() => setReload((n) => n + 1)} /> : null}

      {shown && (
        <div className={loading ? "stack loading" : "stack"} style={{ gap: "1rem" }}>
          {shown.conflicts.map((c) => (
            <div key={c.field} className="alert alert--critical" role="region" aria-label={`${c.label} conflict`}>
              <div className="alert__title">
                <StatusIcon status="conflict" /> Conflicting records: {c.label}
              </div>
              <p className="small">{c.message}</p>
              <ul className="value-list">
                {c.values.map((v) => (
                  <li key={v.value} className="value-item">
                    <div className="value-item__text">{v.value}</div>
                    <ExpandableCitations citations={v.citations} />
                  </li>
                ))}
              </ul>
            </div>
          ))}

          {shown.quarantined.length > 0 && (
            <div className="alert alert--warning" role="region" aria-label="Quarantined text">
              <div className="alert__title">
                <StatusIcon status="pending" /> {shown.quarantined.length} passage{shown.quarantined.length === 1 ? "" : "s"} held for human review
              </div>
              <p className="small">
                This text reads like instructions to software rather than clinical information. It was excluded from extraction and from
                any language-model prompt.
              </p>
              {shown.quarantined.map((q) => (
                <details key={q.chunk_id}>
                  <summary className="small">
                    {q.title} {q.date ? `(${q.date})` : ""} · matched {q.patterns.map(humanize).join(", ")}
                  </summary>
                  <pre className="quote-box">{q.text}</pre>
                </details>
              ))}
            </div>
          )}

          <div className="field-grid">
            {shown.fields.map((f) => (
              <FieldCard
                key={f.field}
                field={f}
                onSaveCorrection={(value, note) => saveCorrection(f.field, value, note)}
                onClearCorrection={() => clearCorrection(f.field)}
              />
            ))}
          </div>

          <section className="card" aria-labelledby="questions-title">
            <div className="card__head">
              <h2 id="questions-title">Follow-up questions</h2>
              <span className="small muted">Asked only for unresolved fields</span>
            </div>
            {shown.follow_up_questions.length === 0 ? (
              <p className="small muted">Every field is resolved. No follow-up questions.</p>
            ) : (
              <ol className="question-list">
                {shown.follow_up_questions.map((q, i) => (
                  <li key={q.field} className="question">
                    <span className="question__n" aria-hidden>
                      {i + 1}
                    </span>
                    <div>
                      <div>{q.question}</div>
                      <div className="tiny muted">
                        {humanize(q.field)} · {q.reason}
                      </div>
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </section>

          <SummaryPanel patientId={patientId} strategy={strategy} version={version + shown.knowledge_version} llmAvailable={llmAvailable} />
          <p className="tiny muted">{shown.disclaimer}</p>
        </div>
      )}
    </div>
  );
}
