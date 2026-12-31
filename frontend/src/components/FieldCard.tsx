import { useState, type FormEvent } from "react";
import { PUBLIC_DEMO } from "../demo";
import type { IntakeField } from "../types";
import { ExpandableCitations } from "./Citations";
import { errorText } from "./ErrorNotice";
import { STATUS_LABELS, StatusBadge } from "./StatusBadge";

interface Props {
  field: IntakeField;
  onSaveCorrection: (value: string, note: string) => Promise<void>;
  onClearCorrection: () => Promise<void>;
}

export function FieldCard({ field, onSaveCorrection, onClearCorrection }: Props) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const headingId = `field-${field.field}`;

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!value.trim()) {
      setError("Enter the value the patient confirmed.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onSaveCorrection(value.trim(), note.trim());
      setEditing(false);
      setValue("");
      setNote("");
    } catch (err) {
      setError(errorText(err).message);
    } finally {
      setBusy(false);
    }
  }

  async function clear() {
    setBusy(true);
    setError(null);
    try {
      await onClearCorrection();
    } catch (err) {
      setError(errorText(err).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <article className="card field-card" aria-labelledby={headingId} data-testid={`field-${field.field}`}>
      <div className="field-card__head">
        <h3 id={headingId}>{field.label}</h3>
        <span className="spacer" />
        <StatusBadge status={field.status} />
      </div>
      {field.correction && field.record_status !== field.status && (
        <p className="tiny muted">Records alone: {STATUS_LABELS[field.record_status]}</p>
      )}
      <p className="field-card__summary">{field.summary}</p>

      {field.correction && (
        <div className="correction">
          <div>
            <strong>Patient-confirmed:</strong> {field.correction.value}
          </div>
          {field.correction.note && <div className="tiny muted">Note: {field.correction.note}</div>}
          <div className="tiny muted">Shown beside the record evidence below; records are not changed.</div>
          <button type="button" className="btn btn--link" disabled={busy} onClick={clear}>
            Remove confirmation
          </button>
        </div>
      )}

      {field.values.length > 0 && (
        <ul className="value-list" aria-label={`${field.label} evidence`}>
          {field.values.map((v) => (
            <li key={`${v.normalized}-${v.value}`} className="value-item">
              <div className="value-item__text">{v.value}</div>
              <ExpandableCitations citations={v.citations} />
            </li>
          ))}
        </ul>
      )}

      {[
        { title: "Pending", items: field.pending_items.filter((v) => v.gap !== "unavailable") },
        { title: "Not available", items: field.pending_items.filter((v) => v.gap === "unavailable") },
      ]
        .filter((group) => group.items.length > 0)
        .map((group) => (
          <div key={group.title} className="stack" style={{ gap: "0.4rem" }}>
            <h4>{group.title}</h4>
            <ul className="value-list" aria-label={`${field.label} ${group.title.toLowerCase()}`}>
              {group.items.map((v) => (
                <li key={v.value} className="value-item">
                  <div className="value-item__text">{v.value}</div>
                  <ExpandableCitations citations={v.citations} />
                </li>
              ))}
            </ul>
          </div>
        ))}

      {!PUBLIC_DEMO && !field.correction && !editing && field.status !== "documented" && field.status !== "none_identified" && (
        <div>
          <button type="button" className="btn btn--ghost btn--small" onClick={() => setEditing(true)}>
            Record patient confirmation
          </button>
        </div>
      )}

      {editing && (
        <form className="stack" style={{ gap: "0.5rem" }} onSubmit={submit} aria-label={`Confirm ${field.label}`}>
          <label className="field-label">
            Value the patient confirmed
            <input type="text" value={value} maxLength={500} onChange={(e) => setValue(e.target.value)} autoFocus />
          </label>
          <label className="field-label">
            Note (optional)
            <input type="text" value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} />
          </label>
          <div className="row">
            <button type="submit" className="btn btn--small" disabled={busy}>
              Save confirmation
            </button>
            <button type="button" className="btn btn--ghost btn--small" onClick={() => setEditing(false)} disabled={busy}>
              Cancel
            </button>
          </div>
        </form>
      )}
      {error && (
        <p role="alert" className="small">
          {error}
        </p>
      )}
    </article>
  );
}
