import type {
  AppConfig,
  CompareResponse,
  DocumentRecord,
  EvaluationResults,
  FieldName,
  GeneratedSummary,
  Health,
  IntakeResult,
  Job,
  PatientSummary,
  RetrievalResult,
  Strategy,
} from "./types";

/** Error carrying the backend's standard error body: {"error": {code, message, details, request_id}}. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;
  readonly requestId: string | null;

  constructor(status: number, code: string, message: string, details: Record<string, unknown> = {}, requestId: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";
/** Longest wait for one API call. Summaries in LLM mode are the slowest (provider timeout plus retries). */
export const REQUEST_TIMEOUT_MS = 90_000;

async function request<T>(path: string, init?: RequestInit, timeoutMs = REQUEST_TIMEOUT_MS): Promise<T> {
  let response: Response;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    response = await fetch(`${BASE}${path}`, { ...init, signal: controller.signal });
  } catch {
    if (controller.signal.aborted) {
      throw new ApiError(0, "timeout", `The OncoIntake API did not answer within ${Math.round(timeoutMs / 1000)} seconds.`);
    }
    throw new ApiError(0, "network_error", "Cannot reach the OncoIntake API. Is the backend running on port 8010?");
  } finally {
    clearTimeout(timer);
  }
  const text = await response.text();
  let body: unknown = null;
  if (text) {
    // non-JSON bodies (e.g. a proxy's HTML error page) fall through as null
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }
  if (!response.ok) {
    const err = (body as { error?: { code?: string; message?: string; details?: Record<string, unknown>; request_id?: string } } | null)?.error;
    const unreachable = !err && [502, 503, 504].includes(response.status);
    throw new ApiError(
      response.status,
      err?.code ?? (unreachable ? "api_unavailable" : "http_error"),
      err?.message ??
        (unreachable
          ? `The OncoIntake API is not answering (HTTP ${response.status}). It may still be loading its models; try again in a few seconds.`
          : `Request failed with HTTP ${response.status}.`),
      err?.details ?? {},
      err?.request_id ?? response.headers.get("x-request-id"),
    );
  }
  if (body === null) {
    // every endpoint answers with JSON; anything else (an HTML page from a misrouted proxy) is not data
    throw new ApiError(response.status, "invalid_response", "The API returned an unexpected response (not JSON).", {}, response.headers.get("x-request-id"));
  }
  return body as T;
}

const json = (method: string, payload: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});

const qs = (params: Record<string, string | undefined>) => {
  const entries = Object.entries(params).filter((e): e is [string, string] => e[1] !== undefined);
  return entries.length ? `?${new URLSearchParams(entries).toString()}` : "";
};

export const api = {
  health: () => request<Health>("/api/health"),
  config: () => request<AppConfig>("/api/config"),
  patients: () => request<PatientSummary[]>("/api/patients"),
  documents: (patientId: string) => request<DocumentRecord[]>(`/api/patients/${encodeURIComponent(patientId)}/documents`),
  intake: (patientId: string, strategy?: Strategy) =>
    request<IntakeResult>(`/api/patients/${encodeURIComponent(patientId)}/intake${qs({ strategy })}`),
  summary: (patientId: string, mode: "offline" | "llm", strategy?: Strategy) =>
    request<GeneratedSummary>(`/api/patients/${encodeURIComponent(patientId)}/summary${qs({ mode, strategy })}`),
  /** Upload with byte-level progress (fetch cannot report upload progress, XHR can). */
  upload: (patientId: string, file: File, onProgress?: (fraction: number) => void) =>
    new Promise<Job>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${BASE}/api/patients/${encodeURIComponent(patientId)}/documents`);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
      };
      xhr.timeout = REQUEST_TIMEOUT_MS;
      xhr.onerror = () => reject(new ApiError(0, "network_error", "Upload failed: cannot reach the OncoIntake API."));
      xhr.ontimeout = () => reject(new ApiError(0, "timeout", "Upload timed out before the API answered."));
      xhr.onload = () => {
        let body: unknown;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          body = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          if (body === null) {
            reject(new ApiError(xhr.status, "invalid_response", "The API returned an unexpected response (not JSON)."));
            return;
          }
          onProgress?.(1);
          resolve(body as Job);
          return;
        }
        const err = (body as { error?: { code?: string; message?: string; details?: Record<string, unknown>; request_id?: string } } | null)?.error;
        reject(new ApiError(xhr.status, err?.code ?? "http_error", err?.message ?? `Upload failed with HTTP ${xhr.status}.`, err?.details ?? {}, err?.request_id ?? null));
      };
      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    }),
  job: (jobId: string) => request<Job>(`/api/jobs/${encodeURIComponent(jobId)}`),
  setCorrection: (patientId: string, field: FieldName, value: string, note?: string) =>
    request<IntakeResult>(`/api/patients/${encodeURIComponent(patientId)}/corrections/${field}`, json("PUT", { value, note: note || null })),
  clearCorrection: (patientId: string, field: FieldName) =>
    request<IntakeResult>(`/api/patients/${encodeURIComponent(patientId)}/corrections/${field}`, { method: "DELETE" }),
  search: (patientId: string, query: string, strategy: Strategy, topK: number) =>
    request<RetrievalResult>("/api/retrieval/search", json("POST", { patient_id: patientId, query, strategy, top_k: topK })),
  compare: (patientId: string, query: string, topK: number) =>
    request<CompareResponse>("/api/retrieval/compare", json("POST", { patient_id: patientId, query, top_k: topK })),
  evaluationResults: () => request<EvaluationResults>("/api/evaluation/results"),
  runEvaluation: () => request<Job>("/api/evaluation/run", { method: "POST" }),
};

export const evaluationFileUrl = (name: "retrieval.csv" | "intake.csv" | "per_query.csv" | "results.json") =>
  `${BASE}/api/evaluation/results/${name}`;

/** Polls a job until it completes or fails. Resolves with the final job either way; gives up after maxWaitMs. */
export async function waitForJob(
  jobId: string,
  onUpdate: (job: Job) => void,
  intervalMs = 400,
  signal?: AbortSignal,
  maxWaitMs = 15 * 60_000,
): Promise<Job> {
  const deadline = Date.now() + maxWaitMs;
  for (;;) {
    if (signal?.aborted) throw new DOMException("Polling aborted", "AbortError");
    if (Date.now() > deadline) {
      throw new ApiError(0, "job_timeout", "The job is taking longer than expected. Its status may still change; refresh to check again.");
    }
    const job = await api.job(jobId);
    onUpdate(job);
    if (job.status === "completed" || job.status === "failed") return job;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}
