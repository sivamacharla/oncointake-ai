"""Ingestion pipeline: extract -> normalize -> metadata -> dedupe -> chunk -> screen -> embed -> index."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from ..config import Settings
from ..errors import IngestionError, patient_not_found
from ..knowledge import KnowledgeBase
from ..logging_setup import get_logger, log_event
from ..models import Chunk, DocumentRecord, IngestResult, PatientInfo
from ..safety import INJECTION_FLAG, detect_injection
from .chunking import chunk_pages
from .extract import check_size, detect_format, extract_document
from .metadata import classify_document_type, default_title, identity_lines, parse_date, split_header
from .normalize import content_fingerprint, normalize_text

log = get_logger("ingestion")
ProgressFn = Callable[[str, int], None]


class IngestionService:
    def __init__(self, settings: Settings, kb: KnowledgeBase):
        self.settings = settings
        self.kb = kb

    def preflight(self, filename: str, size: int) -> None:
        """Cheap checks done before a background job is created."""
        detect_format(filename)
        check_size(size, self.settings.max_upload_bytes)

    def ingest(
        self,
        patient_id: str,
        filename: str,
        data: bytes,
        *,
        source: str = "upload",
        progress: ProgressFn | None = None,
    ) -> IngestResult:
        s = self.settings
        timings: dict[str, float] = {}

        def stage(name: str, pct: int) -> None:
            if progress:
                progress(name, pct)

        def mark(name: str, started: float) -> None:
            timings[name] = round((time.perf_counter() - started) * 1000, 2)

        if not self.kb.has_patient(patient_id):
            raise patient_not_found(patient_id)
        filename = Path(filename).name or "document.txt"

        stage("extracting", 10)
        t0 = time.perf_counter()
        extracted = extract_document(
            filename, data, max_bytes=s.max_upload_bytes, max_pages=s.max_pdf_pages, max_chars=s.max_document_chars
        )
        pages = [normalize_text(p) for p in extracted.pages]
        header, first_body = split_header(pages[0])
        pages[0] = first_body
        meta = {**extracted.meta, **header}
        mark("extract", t0)

        warnings: list[str] = []
        # Every patient ID the document states: JSON metadata, the header, and "PATIENT ID:" lines
        # anywhere in the body (a second page, an appended note). More than one is ambiguous.
        stated = {v for v in (extracted.meta.get("patient_id"), header.get("patient_id")) if v}
        stated |= identity_lines("\n".join(pages))
        if len(stated) > 1:
            raise IngestionError(
                422,
                "conflicting_metadata",
                f"The document names more than one patient ID ({', '.join(sorted(stated))}). It was not ingested.",
                {"patient_ids": sorted(stated)},
            )
        declared = next(iter(stated), None)
        if declared and declared != patient_id:
            raise IngestionError(
                422,
                "patient_mismatch",
                f"The document says it belongs to {declared}, not {patient_id}. It was not ingested.",
                {"declared_patient_id": declared},
            )
        if not declared:
            warnings.append(
                f"The document does not state a patient ID; it was assigned to {patient_id} by the uploader "
                "and is marked as unverified."
            )

        body = "\n".join(pages)
        if not body.strip():
            raise IngestionError(400, "empty_document", "The document has a header but no content.")
        fingerprint = content_fingerprint(json.dumps(meta, sort_keys=True) + "\n" + body)
        duplicate = self.kb.find_duplicate(patient_id, fingerprint)
        if duplicate:
            raise IngestionError(409, "duplicate_document", "This document is already on file for the patient.", {"duplicate_of": duplicate})

        document_type = classify_document_type(meta.get("document_type"), body, filename)
        record_date = parse_date(meta.get("date"))
        if record_date is None:
            record_date = parse_date(body)
            warnings.append(
                "No document date was declared; "
                + (f"the first date in the text ({record_date}) was used." if record_date else "the date is unknown.")
            )
        title = meta.get("title") or default_title(document_type, filename)

        stage("chunking", 30)
        t0 = time.perf_counter()
        page_inputs = [((i + 1) if extracted.page_numbers_known else None, text) for i, text in enumerate(pages)]
        spans = chunk_pages(page_inputs, s.chunk_size, s.chunk_overlap)
        if not spans:
            raise IngestionError(400, "empty_document", "No text content remained after normalization.")
        doc_id = self.kb.reserve_doc_id(patient_id, filename)
        try:
            chunks: list[Chunk] = []
            flagged = 0
            for i, span in enumerate(spans):
                patterns = detect_injection(span.text)
                flagged += bool(patterns)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#c{i}",
                        doc_id=doc_id,
                        patient_id=patient_id,
                        document_type=document_type,
                        title=title,
                        date=record_date,
                        section=span.section,
                        page_start=span.page_start,
                        page_end=span.page_end,
                        chunk_index=i,
                        text=span.text,
                        flags=tuple([INJECTION_FLAG, *patterns]) if patterns else (),
                    )
                )
            if flagged:
                warnings.append(
                    f"{flagged} section(s) look like instructions to an AI system. They are excluded from "
                    "automated extraction and LLM context and need human review."
                )
            mark("chunk", t0)

            stage("embedding", 55)
            t0 = time.perf_counter()
            vectors = self.kb.embedder.embed([c.search_text for c in chunks])
            mark("embed", t0)

            stage("indexing", 80)
            t0 = time.perf_counter()
            record = DocumentRecord(
                doc_id=doc_id,
                patient_id=patient_id,
                filename=filename,
                format=extracted.format,  # type: ignore[arg-type]
                document_type=document_type,
                title=title,
                date=record_date,
                facility=meta.get("facility"),
                content_hash=fingerprint,
                pages=len(pages) if extracted.page_numbers_known else None,
                chunk_count=len(chunks),
                source=source,  # type: ignore[arg-type]
                patient_id_verified=bool(declared),
                flags=[INJECTION_FLAG] if flagged else [],
            )
            self.kb.add_document(record, chunks, vectors)
            mark("index", t0)
        except Exception:
            self.kb.release_doc_id(doc_id)
            raise

        log_event(log, "document_ingested", doc_id=doc_id, patient_id=patient_id, chunks=len(chunks), flagged=flagged, source=source)
        return IngestResult(document=record, chunks=len(chunks), flagged_chunks=flagged, warnings=warnings, timings_ms=timings)


def seed_from_directory(kb: KnowledgeBase, ingestion: IngestionService, data_dir: Path) -> list[dict[str, str]]:
    """Register the synthetic patients and ingest their records. Duplicates are reported, not fatal."""
    manifest = json.loads((data_dir / "patients.json").read_text(encoding="utf-8"))
    for entry in manifest["patients"]:
        kb.register_patient(PatientInfo(**entry))
    report: list[dict[str, str]] = []
    for entry in manifest["patients"]:
        folder = data_dir / "patients" / entry["patient_id"]
        if not folder.is_dir():
            continue
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            try:
                result = ingestion.ingest(entry["patient_id"], path.name, path.read_bytes(), source="seed")
                report.append({"file": f"{entry['patient_id']}/{path.name}", "status": "ingested", "doc_id": result.document.doc_id})
            except IngestionError as exc:
                report.append({"file": f"{entry['patient_id']}/{path.name}", "status": exc.code, "message": exc.message})
                log_event(log, "seed_document_skipped", file=path.name, code=exc.code)
    kb.seed_report = report
    return report
