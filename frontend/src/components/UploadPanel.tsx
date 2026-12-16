import { useRef, useState, type DragEvent } from "react";
import { api, waitForJob } from "../api";
import { bytes, humanize, ms } from "../format";
import type { FieldStatus, Job } from "../types";
import { errorText } from "./ErrorNotice";
import { STATUS_LABELS } from "./StatusBadge";

const ACCEPTED = [".pdf", ".txt", ".json"];
export const PIPELINE = ["uploading", "extracting", "chunking", "embedding", "indexing", "refreshing_intake"] as const;
const STEP_LABEL: Record<(typeof PIPELINE)[number], string> = {
  uploading: "Upload",
  extracting: "Extract text",
  chunking: "Split into sections",
  embedding: "Embed chunks",
  indexing: "Index (BM25 + Qdrant)",
  refreshing_intake: "Refresh intake",
};

type Phase = { kind: "idle" } | { kind: "uploading"; fraction: number; file: File } | { kind: "job"; job: Job; file: File } | { kind: "error"; code: string; message: string; file?: File };

/** Client-side checks mirror the server's; the server re-validates everything. */
export function precheck(file: File, maxBytes: number): string | null {
  const ext = file.name.includes(".") ? file.name.slice(file.name.lastIndexOf(".")).toLowerCase() : "";
  if (!ACCEPTED.includes(ext)) return `Unsupported file type "${ext || file.name}". Upload a PDF, TXT or JSON record.`;
  if (file.size === 0) return "The file is empty.";
  if (file.size > maxBytes) return `The file is ${bytes(file.size)}; the limit is ${bytes(maxBytes)}.`;
  return null;
}

interface Props {
  patientId: string;
  maxBytes: number;
  onIngested: (job: Job) => void;
}

export function UploadPanel({ patientId, maxBytes, onIngested }: Props) {
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const busy = phase.kind === "uploading" || (phase.kind === "job" && (phase.job.status === "queued" || phase.job.status === "running"));

  async function start(file: File) {
    const problem = precheck(file, maxBytes);
    if (problem) {
      setPhase({ kind: "error", code: "rejected_before_upload", message: problem, file });
      return;
    }
    setPhase({ kind: "uploading", fraction: 0, file });
    try {
      const job = await api.upload(patientId, file, (fraction) => setPhase({ kind: "uploading", fraction, file }));
      setPhase({ kind: "job", job, file });
      const final = await waitForJob(job.job_id, (j) => setPhase({ kind: "job", job: j, file }));
      if (final.status === "completed") onIngested(final);
    } catch (err) {
      const { code, message } = errorText(err);
      setPhase({ kind: "error", code, message, file });
    } finally {
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && !busy) void start(file);
  }

  return (
    <section className="card" aria-labelledby="upload-title">
      <div className="card__head">
        <h2 id="upload-title">Add a record</h2>
      </div>
      <div
        className="dropzone"
        data-active={dragging}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <p>Drop a PDF, TXT or JSON file, or</p>
        <label className="btn btn--ghost btn--small" style={{ marginTop: "0.4rem", display: "inline-block" }}>
          Choose file
          <input
            ref={inputRef}
            className="sr-only"
            type="file"
            accept={ACCEPTED.join(",")}
            disabled={busy}
            aria-label={`Upload a record for ${patientId}`}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void start(file);
            }}
          />
        </label>
        <p className="tiny muted" style={{ marginTop: "0.4rem" }}>
          Up to {bytes(maxBytes)}. Synthetic data only. Samples: <code>backend/data/demo_uploads/</code>
        </p>
      </div>
      <UploadProgress phase={phase} />
    </section>
  );
}

function UploadProgress({ phase }: { phase: Phase }) {
  if (phase.kind === "idle") return null;
  if (phase.kind === "error") {
    return (
      <div className="alert alert--error" role="alert" style={{ marginTop: "0.75rem" }}>
        <div className="alert__title">{phase.file ? `${phase.file.name} was not added` : "Upload failed"}</div>
        <p className="small">
          {phase.message} <code>{phase.code}</code>
        </p>
      </div>
    );
  }
  const file = phase.file;
  const job = phase.kind === "job" ? phase.job : null;
  const progress = phase.kind === "uploading" ? Math.round(phase.fraction * 8) : job!.status === "completed" ? 100 : Math.max(job!.progress, 8);
  // job.stages holds *closed* stages with their durations; on failure the last closed stage is where it failed.
  const closed = new Map(job?.stages.map((s) => [s.stage, s.ms]) ?? []);
  const failed = job?.status === "failed";
  const failedStage = failed ? (job!.stages.at(-1)?.stage ?? "extracting") : null;

  return (
    <div className="stack" style={{ marginTop: "0.75rem", gap: "0.5rem" }} aria-live="polite">
      <div className="row small">
        <strong>{file.name}</strong>
        <span className="muted">{bytes(file.size)}</span>
      </div>
      <div className="progress" role="progressbar" aria-label="Ingestion progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}>
        <div className="progress__fill" style={{ width: `${progress}%` }} />
      </div>
      <ol className="stepper">
        {PIPELINE.map((step) => {
          let state: "done" | "active" | "todo" | "failed" = "todo";
          if (step === "uploading") state = phase.kind === "uploading" ? "active" : "done";
          else if (failedStage === step) state = "failed";
          else if (closed.has(step)) state = "done";
          else if (job?.status === "running" && job.stage === step) state = "active";
          return (
            <li key={step} data-state={state}>
              <StepIcon state={state} />
              {STEP_LABEL[step]}
              {state === "failed" && <span className="sr-only"> (failed)</span>}
              {closed.get(step) !== undefined && state === "done" && <span className="ms">{ms(closed.get(step))}</span>}
            </li>
          );
        })}
      </ol>
      {job?.status === "completed" && <IngestOutcome job={job} />}
      {failed && job?.error && (
        <div className="alert alert--error" role="alert">
          <div className="alert__title">{file.name} was not added</div>
          <p className="small">
            {String(job.error.message)} <code>{job.error.code}</code>
          </p>
          {typeof job.error.details?.duplicate_of === "string" && <p className="tiny muted">Already stored as {job.error.details.duplicate_of}</p>}
        </div>
      )}
    </div>
  );
}

function StepIcon({ state }: { state: "done" | "active" | "todo" | "failed" }) {
  const size = 12;
  if (state === "done") return <svg width={size} height={size} viewBox="0 0 12 12" aria-hidden><circle cx="6" cy="6" r="6" fill="var(--good)" /><path d="M3.3 6.2l1.8 1.7 3.6-3.7" stroke="#fff" strokeWidth="1.5" fill="none" /></svg>;
  if (state === "failed") return <svg width={size} height={size} viewBox="0 0 12 12" aria-hidden><circle cx="6" cy="6" r="6" fill="var(--critical)" /><path d="M4 4l4 4M8 4l-4 4" stroke="#fff" strokeWidth="1.5" /></svg>;
  if (state === "active") return <svg width={size} height={size} viewBox="0 0 12 12" aria-hidden><circle cx="6" cy="6" r="5" fill="none" stroke="var(--bar)" strokeWidth="2" /><circle cx="6" cy="6" r="2" fill="var(--bar)" /></svg>;
  return <svg width={size} height={size} viewBox="0 0 12 12" aria-hidden><circle cx="6" cy="6" r="5" fill="none" stroke="var(--baseline)" strokeWidth="1.5" /></svg>;
}

function IngestOutcome({ job }: { job: Job }) {
  const result = job.result as { ingest?: { chunks: number; flagged_chunks: number; warnings: string[]; document: { doc_id: string; document_type: string } }; intake_status?: Record<string, FieldStatus> } | null;
  const ingest = result?.ingest;
  return (
    <div className="alert alert--info" role="status">
      <div className="alert__title">Added {ingest?.document.doc_id}</div>
      {ingest && (
        <p className="small">
          {humanize(ingest.document.document_type)} · {ingest.chunks} chunk{ingest.chunks === 1 ? "" : "s"}
          {ingest.flagged_chunks > 0 && ` · ${ingest.flagged_chunks} held for review`}
        </p>
      )}
      {ingest?.warnings.map((w) => (
        <p key={w} className="tiny">
          {w}
        </p>
      ))}
      {result?.intake_status && (
        <p className="tiny muted">
          Intake now:{" "}
          {Object.entries(result.intake_status)
            .map(([f, s]) => `${humanize(f)} ${STATUS_LABELS[s].toLowerCase()}`)
            .join(" · ")}
        </p>
      )}
    </div>
  );
}
