"""REST endpoints. Interactive docs: /api/docs."""
from __future__ import annotations

import json
import time
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Path, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from .. import __version__
from ..config import STRATEGIES, Strategy
from ..container import Container
from ..errors import AppError
from ..evaluation.runner import RESULT_FILES, run_evaluation
from ..logging_setup import get_logger, log_event
from ..models import (
    Correction,
    DocumentRecord,
    FieldName,
    GeneratedSummary,
    IntakeResult,
    Job,
    PatientSummary,
    RetrievalResult,
)
from ..onboarding.fields import FIELD_SPECS

log = get_logger("api")
router = APIRouter(prefix="/api")
PatientId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,40}$", description="Synthetic patient id, e.g. ONC-1001")]


def get_container(request: Request) -> Container:
    return request.app.state.container


C = Annotated[Container, Depends(get_container)]


# ---------------------------------------------------------------- request bodies
class RetrievalRequest(BaseModel):
    patient_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    query: str = Field(min_length=1, max_length=500)
    strategy: Strategy | None = None
    top_k: int | None = Field(None, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class CorrectionRequest(BaseModel):
    value: str = Field(min_length=1, max_length=500)
    note: str | None = Field(None, max_length=500)

    @field_validator("value")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value.strip()


class CompareResponse(BaseModel):
    patient_id: str
    query: str
    results: dict[str, RetrievalResult]


# ---------------------------------------------------------------- system
@router.get("/health", tags=["system"])
def health(c: C) -> dict[str, Any]:
    vector = c.vector_store.health()
    degraded = (not vector["ok"]) or bool(c.warnings)
    return {
        "status": "degraded" if degraded else "ok",
        "version": __version__,
        "environment": c.settings.environment,
        "uptime_s": round(time.time() - c.started_at, 1),
        "components": {
            "vector_store": vector,
            "embedder": {"name": c.embedder.name, "kind": c.embedder.kind, "dim": c.embedder.dim, "cache": c.embedder.stats()},
            "reranker": {
                "name": c.reranker.name,
                "available": c.reranker.available,
                "cache": c.reranker.stats() if hasattr(c.reranker, "stats") else None,
            },
            "llm": {
                "provider": c.settings.llm_provider,
                "configured": c.generator.llm_available,
                "model": c.settings.llm_model or None,
                "calls_saved_by_cache": c.generator.llm_calls_saved,
            },
        },
        "knowledge": c.kb.stats(),
        "persistence": c.state.stats(),
        "warnings": c.warnings,
    }


@router.get("/config", tags=["system"])
def config(c: C) -> dict[str, Any]:
    s = c.settings
    return {
        "strategies": list(STRATEGIES),
        "default_strategy": s.default_strategy,
        "top_k": s.top_k,
        "candidate_k": s.candidate_k,
        "rrf_k": s.rrf_k,
        "bm25_weight": s.bm25_weight,
        "vector_weight": s.vector_weight,
        "rerank_limit": s.rerank_limit,
        "field_top_k": s.field_top_k,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "max_upload_bytes": s.max_upload_bytes,
        "embedding_model": c.embedder.name,
        "reranker_model": c.reranker.name,
        "llm_available": c.generator.llm_available,
        "fields": [{"name": f.name, "label": f.label} for f in FIELD_SPECS],
    }


# ---------------------------------------------------------------- patients & documents
@router.get("/patients", tags=["patients"])
def list_patients(c: C) -> list[PatientSummary]:
    out = []
    for pid in sorted(c.kb.patient_ids()):
        info = c.kb.patients[pid]
        out.append(
            PatientSummary(**info.model_dump(), document_count=len(c.kb.documents_for(pid)), chunk_count=len(c.kb.chunks_for(pid)))
        )
    return out


@router.get("/patients/{patient_id}/documents", tags=["patients"])
def list_documents(patient_id: PatientId, c: C) -> list[DocumentRecord]:
    c.access.authorize(patient_id)
    return c.kb.documents_for(patient_id)


@router.post("/patients/{patient_id}/documents", status_code=202, tags=["patients"])
async def upload_document(patient_id: PatientId, background: BackgroundTasks, c: C, file: UploadFile = File(...)) -> Job:
    """Upload a PDF, TXT or JSON record. Returns a job; poll /api/jobs/{job_id} for progress."""
    c.access.authorize(patient_id)
    filename = file.filename or "upload.txt"
    data = await file.read(c.settings.max_upload_bytes + 1)
    c.ingestion.preflight(filename, len(data))
    job = c.jobs.create("ingest", patient_id, filename)
    background.add_task(_run_ingest_job, c, job.job_id, patient_id, filename, data)
    return job


def _run_ingest_job(c: Container, job_id: str, patient_id: str, filename: str, data: bytes) -> None:
    try:
        result = c.ingestion.ingest(patient_id, filename, data, progress=lambda st, pct: c.jobs.stage(job_id, st, pct))
        if c.state.enabled:
            try:
                c.state.save_upload(patient_id, filename, data, result.document.doc_id)
            except Exception as exc:  # the document is indexed; say plainly that it will not survive a restart
                log_event(log, "upload_not_persisted", job_id=job_id, error=repr(exc))
                result.warnings.append("The document is indexed but could not be saved to disk; it will be lost on restart.")
        c.jobs.stage(job_id, "refreshing_intake", 92)
        intake = c.engine.build_intake(patient_id)
        c.jobs.complete(
            job_id,
            {"ingest": result.model_dump(mode="json"), "intake_status": {f.field: f.status for f in intake.fields}},
        )
    except AppError as exc:
        c.jobs.fail(job_id, {"code": exc.code, "message": exc.message, "details": exc.details})
    except Exception as exc:  # pragma: no cover - defensive
        log_event(log, "ingest_job_crashed", job_id=job_id, error=repr(exc))
        c.jobs.fail(job_id, {"code": "internal_error", "message": "Unexpected ingestion failure."})


@router.get("/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: Annotated[str, Path(pattern=r"^[a-f0-9]{16}$")], c: C) -> Job:
    return c.jobs.get(job_id)


# ---------------------------------------------------------------- intake
@router.get("/patients/{patient_id}/intake", tags=["intake"])
def get_intake(patient_id: PatientId, c: C, strategy: Strategy | None = None) -> IntakeResult:
    return c.engine.build_intake(patient_id, strategy)


@router.get("/patients/{patient_id}/summary", tags=["intake"])
def get_summary(
    patient_id: PatientId, c: C, strategy: Strategy | None = None, mode: Literal["offline", "llm"] = "offline"
) -> GeneratedSummary:
    intake = c.engine.build_intake(patient_id, strategy)
    return c.generator.generate(intake, mode)


@router.put("/patients/{patient_id}/corrections/{field}", tags=["intake"])
def put_correction(patient_id: PatientId, field: FieldName, body: CorrectionRequest, c: C) -> IntakeResult:
    """Record a user correction. Shown as 'user_confirmed'; the record evidence is kept alongside it."""
    c.access.authorize(patient_id)
    correction = Correction(field=field, value=body.value, note=body.note)
    c.state.save_correction(patient_id, correction)  # disk first: a failed write must not leave a correction that vanishes on restart
    c.kb.set_correction(patient_id, correction)
    log_event(log, "correction_saved", patient_id=patient_id, field=field)
    return c.engine.build_intake(patient_id)


@router.delete("/patients/{patient_id}/corrections/{field}", tags=["intake"])
def delete_correction(patient_id: PatientId, field: FieldName, c: C) -> IntakeResult:
    c.access.authorize(patient_id)
    if not c.kb.remove_correction(patient_id, field):
        raise AppError(404, "correction_not_found", f"No correction is stored for '{field}'.")
    c.state.delete_correction(patient_id, field)
    return c.engine.build_intake(patient_id)


# ---------------------------------------------------------------- retrieval debugger
@router.post("/retrieval/search", tags=["retrieval"])
def search(body: RetrievalRequest, c: C) -> RetrievalResult:
    return c.retrieval.retrieve(body.patient_id, body.query, body.strategy, body.top_k)


@router.post("/retrieval/compare", tags=["retrieval"])
def compare(body: RetrievalRequest, c: C) -> CompareResponse:
    results = {s: c.retrieval.retrieve(body.patient_id, body.query, s, body.top_k) for s in STRATEGIES}
    return CompareResponse(patient_id=body.patient_id, query=body.query, results=results)


# ---------------------------------------------------------------- evaluation
@router.get("/evaluation/results", tags=["evaluation"])
def evaluation_results(c: C) -> dict[str, Any]:
    path = c.settings.eval_results_dir / RESULT_FILES["json"]
    if not path.exists():
        raise AppError(404, "no_evaluation_results", "No evaluation has been run yet. Run scripts/run_eval.py or POST /api/evaluation/run.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/evaluation/results/{name}", tags=["evaluation"])
def evaluation_file(name: Literal["retrieval.csv", "intake.csv", "per_query.csv", "results.json"], c: C) -> FileResponse:
    key = {"retrieval.csv": "retrieval_csv", "intake.csv": "intake_csv", "per_query.csv": "per_query_csv", "results.json": "json"}[name]
    path = c.settings.eval_results_dir / RESULT_FILES[key]
    if not path.exists():
        raise AppError(404, "no_evaluation_results", "No evaluation has been run yet.")
    return FileResponse(path, media_type="text/csv" if name.endswith(".csv") else "application/json", filename=name)


@router.post("/evaluation/run", status_code=202, tags=["evaluation"])
def start_evaluation(background: BackgroundTasks, c: C) -> Job:
    """Re-run the evaluation on a fresh copy of the seed data (uploads and corrections excluded)."""
    if c.jobs.running("evaluation"):
        raise AppError(409, "evaluation_running", "An evaluation is already running.")
    job = c.jobs.create("evaluation")
    background.add_task(_run_eval_job, c, job.job_id)
    return job


def _run_eval_job(c: Container, job_id: str) -> None:
    if not c.evaluation_lock.acquire(blocking=False):
        c.jobs.fail(job_id, {"code": "evaluation_running", "message": "An evaluation is already running."})
        return
    try:
        results = run_evaluation(
            c.settings, c.embedder, c.reranker, progress=lambda st, pct: c.jobs.stage(job_id, st, pct), write=True
        )
        c.jobs.complete(job_id, {"generated_at": results["metadata"]["generated_at"], "files": list(RESULT_FILES.values())})
    except Exception as exc:  # pragma: no cover - defensive
        log_event(log, "evaluation_failed", error=repr(exc))
        c.jobs.fail(job_id, {"code": "evaluation_failed", "message": str(exc)})
    finally:
        c.evaluation_lock.release()
