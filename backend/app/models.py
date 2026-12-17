"""Pydantic models shared by ingestion, retrieval, onboarding, generation and the API."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import Strategy

DocumentType = Literal[
    "pathology_report",
    "oncology_consultation",
    "laboratory_report",
    "biomarker_report",
    "treatment_history",
    "medication_reconciliation",
    "intake_form",
    "referral_note",
    "outside_records_summary",
    "patient_message",
    "other",
]
DOCUMENT_TYPES: tuple[str, ...] = DocumentType.__args__  # type: ignore[attr-defined]

FieldName = Literal[
    "diagnosis", "stage", "treatment_history", "biomarkers", "patient_goals", "pending_documentation"
]
FIELD_NAMES: tuple[str, ...] = FieldName.__args__  # type: ignore[attr-defined]

FieldStatus = Literal["documented", "missing", "pending", "conflict", "user_confirmed", "none_identified"]
RESOLVED_STATUSES = {"documented", "user_confirmed", "none_identified"}


def utcnow() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------- documents & chunks
class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    patient_id: str
    document_type: str
    title: str
    date: str | None = None
    section: str
    page_start: int | None = None
    page_end: int | None = None
    chunk_index: int
    text: str
    flags: tuple[str, ...] = ()

    @property
    def search_text(self) -> str:
        """Text that is indexed: document title and section give each chunk its context."""
        return f"{self.title}. {self.section.title()}. {self.text}"


class DocumentRecord(BaseModel):
    doc_id: str
    patient_id: str
    filename: str
    format: Literal["pdf", "txt", "json"]
    document_type: str
    title: str
    date: str | None = None
    facility: str | None = None
    content_hash: str
    pages: int | None = None
    chunk_count: int
    source: Literal["seed", "upload", "restored"]
    # True when the document itself states this patient's ID; False when the ID was assigned by the
    # uploader and could not be checked against the document.
    patient_id_verified: bool = False
    flags: list[str] = []
    ingested_at: datetime = Field(default_factory=utcnow)


class PatientInfo(BaseModel):
    patient_id: str
    label: str
    scenario: str


class PatientSummary(PatientInfo):
    document_count: int
    chunk_count: int


# ---------------------------------------------------------------- retrieval
class StageScore(BaseModel):
    rank: int | None = None
    score: float | None = None


class RetrievalHit(BaseModel):
    rank: int
    score: float
    chunk: Chunk
    stages: dict[str, StageScore] = {}
    # Identical text repeated elsewhere in the same document (e.g. on another page). Shown once,
    # with every location kept.
    duplicate_chunk_ids: list[str] = []
    pages: list[int] = []


class RankedId(BaseModel):
    chunk_id: str
    rank: int
    score: float


class RetrievalResult(BaseModel):
    patient_id: str
    query: str
    strategy: Strategy
    top_k: int
    hits: list[RetrievalHit]
    stage_rankings: dict[str, list[RankedId]] = {}
    timings_ms: dict[str, float] = {}
    warnings: list[str] = []
    blocked_cross_patient: int = 0
    embedder: str | None = None
    reranker: str | None = None
    # True when the query matched nothing in this patient's records above the relevance floors.
    no_answer: bool = False
    thresholds: dict[str, float | str | None] = {}
    below_threshold: dict[str, int] = {}  # candidates dropped by each floor


# ---------------------------------------------------------------- onboarding
class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    document_type: str
    title: str
    date: str | None
    section: str
    page_start: int | None = None
    page_end: int | None = None
    quote: str


class FieldValue(BaseModel):
    value: str
    normalized: str
    citations: list[Citation]
    gap: Literal["pending", "unavailable"] | None = None  # set on pending_items: awaited vs recorded as unknown


class Correction(BaseModel):
    field: FieldName
    value: str
    note: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class FollowUpQuestion(BaseModel):
    field: FieldName
    reason: Literal["missing", "pending", "conflict"]
    question: str
    citations: list[str] = []
    origin: Literal["deterministic", "llm"] = "deterministic"


class ConflictAlert(BaseModel):
    field: FieldName
    label: str
    message: str
    values: list[FieldValue]


class QuarantinedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    date: str | None
    patterns: list[str]
    text: str


class IntakeField(BaseModel):
    field: FieldName
    label: str
    status: FieldStatus
    record_status: FieldStatus
    summary: str
    values: list[FieldValue] = []
    pending_items: list[FieldValue] = []
    correction: Correction | None = None
    retrieved_chunk_ids: list[str] = []


class IntakeResult(BaseModel):
    patient_id: str
    strategy: Strategy
    fields: list[IntakeField]
    follow_up_questions: list[FollowUpQuestion]
    conflicts: list[ConflictAlert]
    quarantined: list[QuarantinedChunk]
    completeness: dict[str, int]
    knowledge_version: int
    timings_ms: dict[str, float] = {}
    disclaimer: str = (
        "Synthetic records only. Intake-support prototype, not medical advice, diagnosis, "
        "or a clinical decision system. Conflicts must be resolved by the patient's care team."
    )


# ---------------------------------------------------------------- generation
class SummaryStatement(BaseModel):
    field: FieldName
    text: str
    citations: list[str] = []
    origin: Literal["deterministic", "llm"] = "deterministic"


class GuardrailRejection(BaseModel):
    kind: Literal["statement", "question"]
    field: str | None
    text: str
    reasons: list[str]


class GuardrailReport(BaseModel):
    checked: int = 0
    accepted: int = 0
    rejected: list[GuardrailRejection] = []
    backfilled: int = 0


class GeneratedSummary(BaseModel):
    patient_id: str
    generation_mode: Literal["deterministic_offline", "llm", "deterministic_fallback"]
    provider: str
    model: str | None = None
    statements: list[SummaryStatement]
    follow_up_questions: list[FollowUpQuestion]
    guardrails: GuardrailReport = GuardrailReport()
    fallback_reason: str | None = None
    cached: bool = False
    latency_ms: float = 0.0
    note: str = ""


# ---------------------------------------------------------------- ingestion & jobs
class IngestResult(BaseModel):
    document: DocumentRecord
    chunks: int
    flagged_chunks: int
    warnings: list[str] = []
    timings_ms: dict[str, float] = {}


JobStatus = Literal["queued", "running", "completed", "failed"]


class JobStage(BaseModel):
    stage: str
    ms: float


class Job(BaseModel):
    job_id: str
    kind: Literal["ingest", "evaluation"]
    patient_id: str | None = None
    filename: str | None = None
    status: JobStatus = "queued"
    stage: str = "queued"
    progress: int = 0
    stages: list[JobStage] = []
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
