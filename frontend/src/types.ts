// Mirrors the backend's Pydantic models (backend/app/models.py). Keep in sync.

export type Strategy = "bm25" | "vector" | "hybrid" | "hybrid_rerank";
export const STRATEGIES: Strategy[] = ["bm25", "vector", "hybrid", "hybrid_rerank"];
export const STRATEGY_LABELS: Record<Strategy, string> = {
  bm25: "BM25 (keyword)",
  vector: "Vector (dense)",
  hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + rerank",
};

export type FieldName = "diagnosis" | "stage" | "treatment_history" | "biomarkers" | "patient_goals" | "pending_documentation";
export type FieldStatus = "documented" | "missing" | "pending" | "conflict" | "user_confirmed" | "none_identified";

export interface PatientSummary {
  patient_id: string;
  label: string;
  scenario: string;
  document_count: number;
  chunk_count: number;
}

export interface DocumentRecord {
  doc_id: string;
  patient_id: string;
  filename: string;
  format: "pdf" | "txt" | "json";
  document_type: string;
  title: string;
  date: string | null;
  facility: string | null;
  pages: number | null;
  chunk_count: number;
  source: "seed" | "upload" | "restored";
  /** False when the document did not state a patient ID and was assigned by the uploader. */
  patient_id_verified?: boolean;
  flags: string[];
  ingested_at: string;
}

export interface Chunk {
  chunk_id: string;
  doc_id: string;
  patient_id: string;
  document_type: string;
  title: string;
  date: string | null;
  section: string;
  page_start: number | null;
  page_end: number | null;
  chunk_index: number;
  text: string;
  flags: string[];
}

export interface StageScore {
  rank: number | null;
  score: number | null;
}

export interface RetrievalHit {
  rank: number;
  score: number;
  chunk: Chunk;
  stages: Record<string, StageScore>;
  /** Chunks with identical text in the same document and section, merged into this hit. */
  duplicate_chunk_ids?: string[];
  pages?: number[];
}

export interface RetrievalResult {
  patient_id: string;
  query: string;
  strategy: Strategy;
  top_k: number;
  hits: RetrievalHit[];
  stage_rankings: Record<string, { chunk_id: string; rank: number; score: number }[]>;
  timings_ms: Record<string, number>;
  warnings: string[];
  blocked_cross_patient: number;
  embedder: string | null;
  reranker: string | null;
  /** True when no passage passed the relevance thresholds (an off-topic query). */
  no_answer?: boolean;
  thresholds?: { vector_min_score?: number | null; rerank_min_score?: number | null; vector_rule?: string | null; source?: string };
  below_threshold?: Record<string, number>;
}

export interface CompareResponse {
  patient_id: string;
  query: string;
  results: Record<Strategy, RetrievalResult>;
}

export interface Citation {
  chunk_id: string;
  doc_id: string;
  document_type: string;
  title: string;
  date: string | null;
  section: string;
  page_start: number | null;
  page_end: number | null;
  quote: string;
}

export interface FieldValue {
  value: string;
  normalized: string;
  citations: Citation[];
  /** For pending_items: "pending" (requested, not back yet) or "unavailable" (listed without a result). */
  gap?: "pending" | "unavailable" | null;
}

export interface Correction {
  field: FieldName;
  value: string;
  note: string | null;
  created_at: string;
}

export interface FollowUpQuestion {
  field: FieldName;
  reason: "missing" | "pending" | "conflict";
  question: string;
  citations: string[];
  origin: "deterministic" | "llm";
}

export interface ConflictAlert {
  field: FieldName;
  label: string;
  message: string;
  values: FieldValue[];
}

export interface QuarantinedChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  date: string | null;
  patterns: string[];
  text: string;
}

export interface IntakeField {
  field: FieldName;
  label: string;
  status: FieldStatus;
  record_status: FieldStatus;
  summary: string;
  values: FieldValue[];
  pending_items: FieldValue[];
  correction: Correction | null;
  retrieved_chunk_ids: string[];
}

export interface IntakeResult {
  patient_id: string;
  strategy: Strategy;
  fields: IntakeField[];
  follow_up_questions: FollowUpQuestion[];
  conflicts: ConflictAlert[];
  quarantined: QuarantinedChunk[];
  completeness: { resolved: number; total: number };
  knowledge_version: number;
  timings_ms: Record<string, number>;
  disclaimer: string;
}

export interface SummaryStatement {
  field: FieldName;
  text: string;
  citations: string[];
  origin: "deterministic" | "llm";
}

export interface GeneratedSummary {
  patient_id: string;
  generation_mode: "deterministic_offline" | "llm" | "deterministic_fallback";
  provider: string;
  model: string | null;
  statements: SummaryStatement[];
  follow_up_questions: FollowUpQuestion[];
  guardrails: {
    checked: number;
    accepted: number;
    rejected: { kind: string; field: string | null; text: string; reasons: string[] }[];
    backfilled: number;
  };
  fallback_reason: string | null;
  cached: boolean;
  latency_ms: number;
  note: string;
}

export interface JobStage {
  stage: string;
  ms: number;
}

export interface Job {
  job_id: string;
  kind: "ingest" | "evaluation";
  patient_id: string | null;
  filename: string | null;
  status: "queued" | "running" | "completed" | "failed";
  stage: string;
  progress: number;
  stages: JobStage[];
  result: Record<string, unknown> | null;
  error: { code: string; message: string; details?: Record<string, unknown> } | null;
}

export interface Health {
  status: "ok" | "degraded";
  version: string;
  components: {
    vector_store: { ok: boolean; mode: string; points?: number; error?: string };
    embedder: { name: string; kind: string; dim: number; cache: Record<string, number> };
    reranker: { name: string; available: boolean };
    llm: { provider: string; configured: boolean; model: string | null; calls_saved_by_cache: number };
  };
  knowledge: Record<string, number>;
  warnings: string[];
}

export interface AppConfig {
  strategies: Strategy[];
  default_strategy: Strategy;
  top_k: number;
  max_upload_bytes: number;
  llm_available: boolean;
  embedding_model: string;
  reranker_model: string;
  fields: { name: FieldName; label: string }[];
}

export interface BinaryScores {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  accuracy: number | null;
}

export interface RetrievalMetrics {
  queries: number;
  precision_at_k: number;
  recall_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  hit_rate_at_1: number;
  latency_ms_mean: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
  cross_patient_hits: number;
  leakage_probe_queries: number;
  leakage_probe_hits: number;
  by_query_type: Record<string, { queries: number; mrr: number; recall_at_k: number; ndcg_at_k: number }>;
}

export interface IntakeMetrics {
  patients: number;
  field_status_accuracy: number;
  missing_detection: BinaryScores;
  pending_detection: BinaryScores;
  conflict_detection: BinaryScores;
  stage_value_accuracy: number;
  citation_accuracy: number;
  citations_checked: number;
  deterministic_unsupported_claim_rate: number;
  statements_checked: number;
  intake_latency_ms_mean: number;
  intake_latency_ms_p95: number;
}

export interface GuardrailOutcome {
  id: string;
  category: string;
  expected: string;
  rejected: boolean;
  correct: boolean;
  reasons: string[];
}

export interface EvaluationResults {
  metadata: {
    generated_at: string;
    k: number;
    embedder: { name: string; kind: string };
    reranker: { name: string; available: boolean };
    dataset: Record<string, unknown> & { retrieval_queries: number; patients: number; guardrail_cases: number };
    environment: { platform: string; python: string; cpu_count: number };
    notes: string[];
  };
  retrieval: Record<Strategy, RetrievalMetrics>;
  intake: Record<Strategy, IntakeMetrics>;
  intake_mismatches: Record<Strategy, { mismatches: { patient_id: string; field: string; expected: string; predicted: string }[] }>;
  guardrails: {
    cases: number;
    rejection: BinaryScores;
    by_category: Record<string, { cases: number; correct: number }>;
    missed: GuardrailOutcome[];
    outcomes: GuardrailOutcome[];
  };
}
