"""Builds the structured intake: per-field retrieval -> extraction -> status -> follow-up questions."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict

from ..config import Settings, Strategy
from ..knowledge import KnowledgeBase
from ..models import (
    RESOLVED_STATUSES,
    Chunk,
    Citation,
    ConflictAlert,
    FieldValue,
    FollowUpQuestion,
    IntakeField,
    IntakeResult,
    QuarantinedChunk,
)
from ..retrieval.service import RetrievalService
from ..safety import INJECTION_FLAG
from .extract import EXTRACTORS, Finding, diagnosis_profile, profiles_conflict, stages_conflict
from .fields import FIELD_SPECS, FieldSpec

# Display order when several records agree: primary sources first.
SOURCE_PRIORITY = {
    "pathology_report": 0,
    "biomarker_report": 1,
    "oncology_consultation": 2,
    "treatment_history": 3,
    "laboratory_report": 4,
    "medication_reconciliation": 5,
    "intake_form": 6,
    "referral_note": 7,
    "outside_records_summary": 8,
    "other": 9,
    "patient_message": 10,
}


def citation_for(finding: Finding) -> Citation:
    c = finding.chunk
    return Citation(
        chunk_id=c.chunk_id,
        doc_id=c.doc_id,
        document_type=c.document_type,
        title=c.title,
        date=c.date,
        section=c.section,
        page_start=c.page_start,
        page_end=c.page_end,
        quote=finding.quote,
    )


def group_values(findings: list[Finding]) -> list[FieldValue]:
    ordered = sorted(findings, key=lambda f: (SOURCE_PRIORITY.get(f.chunk.document_type, 9), -(_date_num(f.chunk.date)), f.chunk.chunk_id))
    groups: OrderedDict[str, list[Finding]] = OrderedDict()
    for f in ordered:
        groups.setdefault(f.key, []).append(f)
    values = []
    for key, items in groups.items():
        seen: set[tuple[str, str]] = set()
        cites = []
        for f in items:
            if (f.chunk.chunk_id, f.quote) not in seen:
                seen.add((f.chunk.chunk_id, f.quote))
                cites.append(citation_for(f))
        gap = items[0].kind if items[0].kind in ("pending", "unavailable") else None
        values.append(FieldValue(value=items[0].value, normalized=key, citations=cites, gap=gap))
    return values


def _is_later(value: Finding, gap: Finding) -> bool:
    return bool(gap.chunk.date and value.chunk.date and value.chunk.date > gap.chunk.date)


def is_superseded(field: str, gap: Finding, values: list[Finding]) -> bool:
    """A pending or unavailable item is closed only by a later record about the same thing.

    Biomarkers: every marker the item names needs a later result ("EGFR: pending" is not closed
    by a later "HER2: negative"). An item that names no marker is closed only by a later full
    biomarker report. Other fields: any later documented value for the field closes it.
    """
    later = [v for v in values if _is_later(v, gap)]
    if not later:
        return False
    if gap.subjects:
        return all(any(v.category == subject for v in later) for subject in gap.subjects)
    if field == "biomarkers":
        return any(v.chunk.document_type == "biomarker_report" for v in later)
    return True


def _date_num(date: str | None) -> int:
    return int(date.replace("-", "")) if date else 0


def _source(f: Finding) -> str:
    return f"{f.chunk.title}, {f.chunk.date or 'undated'}"


def detect_conflict(field: str, values: list[Finding]) -> list[list[Finding]] | None:
    """Return the conflicting groups of findings, or None if the records agree."""
    if field == "stage":
        cats = sorted({f.category for f in values if f.category})
        for i, a in enumerate(cats):
            for b in cats[i + 1 :]:
                if stages_conflict(a, b):
                    return [[f for f in values if f.category == c] for c in cats]
    elif field == "diagnosis":
        for i, a in enumerate(values):
            for b in values[i + 1 :]:
                if profiles_conflict(a.value, b.value):
                    groups: OrderedDict[tuple, list[Finding]] = OrderedDict()
                    for f in values:
                        sites, hist = diagnosis_profile(f.value)
                        if sites or hist:
                            groups.setdefault((sites, hist), []).append(f)
                    return list(groups.values())
    elif field == "treatment_history":
        cats = {f.category for f in values}
        if {"none", "received"} <= cats:
            return [[f for f in values if f.category == "received"], [f for f in values if f.category == "none"]]
    elif field == "biomarkers":
        by_marker: dict[str, set[str]] = {}
        for f in values:
            by_marker.setdefault(f.category or "", set()).add(f.key)
        for keys in by_marker.values():
            if len(keys) > 1:
                return [[f for f in values if f.key == k] for k in sorted(keys)]
    return None


class OnboardingEngine:
    def __init__(self, settings: Settings, kb: KnowledgeBase, retrieval: RetrievalService):
        self.settings = settings
        self.kb = kb
        self.retrieval = retrieval
        self._cache: OrderedDict[tuple, IntakeResult] = OrderedDict()
        self._lock = threading.Lock()
        self._inflight: dict[tuple, threading.Lock] = {}

    # ------------------------------------------------------------------ public
    def build_intake(self, patient_id: str, strategy: Strategy | None = None) -> IntakeResult:
        strategy = strategy or self.settings.default_strategy
        self.retrieval.access.authorize(patient_id)
        cache_key = (patient_id, strategy, self.kb.version, self.settings.field_top_k)
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]
            key_lock = self._inflight.setdefault(cache_key, threading.Lock())
        # Single flight: concurrent requests for the same intake (the UI asks for the intake and the
        # summary at once) wait for one build instead of running the same reranker work twice.
        with key_lock:
            try:
                with self._lock:
                    if cache_key in self._cache:
                        self._cache.move_to_end(cache_key)
                        return self._cache[cache_key]
                result = self._build(patient_id, strategy)
                with self._lock:
                    self._cache[cache_key] = result
                    while len(self._cache) > 128:
                        self._cache.popitem(last=False)
                return result
            finally:
                with self._lock:
                    self._inflight.pop(cache_key, None)

    # ------------------------------------------------------------------ internals
    def _retrieve_for(self, patient_id: str, spec: FieldSpec, strategy: Strategy) -> list[Chunk]:
        seen: OrderedDict[str, Chunk] = OrderedDict()
        for query in spec.queries:
            result = self.retrieval.retrieve(patient_id, query, strategy, self.settings.field_top_k)
            for hit in result.hits:
                seen.setdefault(hit.chunk.chunk_id, hit.chunk)
        return list(seen.values())

    def _build(self, patient_id: str, strategy: Strategy) -> IntakeResult:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        corrections = self.kb.corrections_for(patient_id)
        fields: list[IntakeField] = []
        questions: list[FollowUpQuestion] = []
        conflicts: list[ConflictAlert] = []
        all_retrieved: OrderedDict[str, Chunk] = OrderedDict()
        superseded_quotes: set[str] = set()
        covered_pending_quotes: set[str] = set()

        for spec in FIELD_SPECS:
            t0 = time.perf_counter()
            retrieved = self._retrieve_for(patient_id, spec, strategy)
            timings[f"retrieve_{spec.name}_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            for chunk in retrieved:
                all_retrieved.setdefault(chunk.chunk_id, chunk)
            if spec.name == "pending_documentation":
                continue  # built last, from every field's evidence
            usable = [c for c in retrieved if INJECTION_FLAG not in c.flags]
            findings = [f for c in usable for f in EXTRACTORS[spec.name](c)]
            field, alert, question, superseded = self._resolve(spec, findings, [c.chunk_id for c in retrieved])
            superseded_quotes |= superseded
            if question and question.reason == "pending":
                covered_pending_quotes |= {p.citations[0].quote for p in field.pending_items if p.citations}
            fields.append(field)
            if alert:
                conflicts.append(alert)
            if question:
                questions.append(question)

        pending_field, pending_question = self._pending_documentation(
            list(all_retrieved.values()), superseded_quotes, covered_pending_quotes
        )
        fields.append(pending_field)
        if pending_question:
            questions.append(pending_question)

        for field in fields:
            correction = corrections.get(field.field)
            if correction:
                field.correction = correction
                field.status = "user_confirmed"
                field.summary = f"Confirmed by user: {correction.value}"
        questions = [q for q in questions if q.field not in corrections]

        quarantined = [
            QuarantinedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                title=c.title,
                date=c.date,
                patterns=[f for f in c.flags if f != INJECTION_FLAG],
                text=c.text,
            )
            for c in self.kb.chunks_for(patient_id)
            if INJECTION_FLAG in c.flags
        ]
        resolved = sum(f.status in RESOLVED_STATUSES for f in fields)
        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
        return IntakeResult(
            patient_id=patient_id,
            strategy=strategy,
            fields=fields,
            follow_up_questions=questions,
            conflicts=conflicts,
            quarantined=quarantined,
            completeness={"resolved": resolved, "total": len(fields)},
            knowledge_version=self.kb.version,
            timings_ms=timings,
        )

    def _resolve(
        self, spec: FieldSpec, findings: list[Finding], retrieved_ids: list[str]
    ) -> tuple[IntakeField, ConflictAlert | None, FollowUpQuestion | None, set[str]]:
        values = [f for f in findings if f.kind == "value"]
        gaps = [f for f in findings if f.kind in ("pending", "unavailable")]
        active, superseded = [], set()
        for g in gaps:
            if is_superseded(spec.name, g, values):
                superseded.add(g.quote)
            else:
                active.append(g)

        conflict_groups = detect_conflict(spec.name, values) if values else None
        grouped_values = group_values(values)
        pending_items = group_values(active)
        alert = question = None

        if conflict_groups:
            status = "conflict"
            reps = [group_values(g)[0] for g in conflict_groups if g]
            for rep, group in zip(reps, [g for g in conflict_groups if g]):
                rep.citations = [c for v in group_values(group) for c in v.citations]
            described = " vs ".join(f"{r.value} ({r.citations[0].title}, {r.citations[0].date or 'undated'})" for r in reps)
            summary = f"Conflicting records: {described}"
            alert = ConflictAlert(
                field=spec.name,  # type: ignore[arg-type]
                label=spec.label,
                message=f"Records disagree on {spec.label.lower()}. The care team should confirm which is current; this system does not choose.",
                values=reps,
            )
            question = FollowUpQuestion(
                field=spec.name,  # type: ignore[arg-type]
                reason="conflict",
                question=(
                    f"Your records list different {spec.label.lower()} information: {described}. "
                    "Could your care team confirm which is current?"
                ),
                citations=[c.chunk_id for r in reps for c in r.citations],
            )
        elif active:
            status = "pending"
            first = pending_items[0]
            label = "Not available" if first.gap == "unavailable" else "Pending"
            summary = (f"{grouped_values[0].value} Incomplete: {first.value}" if grouped_values else f"{label}: {first.value}")
            ask = (
                f'Your records list "{first.value}" without a result. Do you have this result, or a record you can share?'
                if first.gap == "unavailable"
                else f'Your records note: "{first.value}" Do you have an update, or a record you can share?'
            )
            question = FollowUpQuestion(
                field=spec.name,  # type: ignore[arg-type]
                reason="pending",
                question=ask,
                citations=[c.chunk_id for p in pending_items for c in p.citations],
            )
        elif grouped_values:
            status = "documented"
            extra = len(grouped_values) - 1
            summary = grouped_values[0].value + (f" (+{extra} more consistent record{'s' if extra > 1 else ''})" if extra else "")
        else:
            status = "missing"
            summary = "No supporting record found in the retrieved evidence."
            if spec.missing_question:
                question = FollowUpQuestion(field=spec.name, reason="missing", question=spec.missing_question)  # type: ignore[arg-type]

        field = IntakeField(
            field=spec.name,  # type: ignore[arg-type]
            label=spec.label,
            status=status,  # type: ignore[arg-type]
            record_status=status,  # type: ignore[arg-type]
            summary=summary,
            values=grouped_values,
            pending_items=pending_items,
            retrieved_chunk_ids=retrieved_ids,
        )
        return field, alert, question, superseded

    def _pending_documentation(
        self, chunks: list[Chunk], superseded: set[str], covered: set[str]
    ) -> tuple[IntakeField, FollowUpQuestion | None]:
        spec = next(s for s in FIELD_SPECS if s.name == "pending_documentation")
        usable = [c for c in chunks if INJECTION_FLAG not in c.flags]
        findings = [f for c in usable for f in EXTRACTORS["pending_documentation"](c) if f.quote not in superseded]
        items = group_values(findings)
        if items:
            status, summary = "pending", f"{len(items)} pending item{'s' if len(items) > 1 else ''} noted in the records."
        else:
            status, summary = "none_identified", "No pending items identified in the retrieved records."
        field = IntakeField(
            field="pending_documentation",
            label=spec.label,
            status=status,  # type: ignore[arg-type]
            record_status=status,  # type: ignore[arg-type]
            summary=summary,
            pending_items=items,
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
        )
        uncovered = [i for i in items if not any(c.quote in covered for c in i.citations)]
        question = None
        if uncovered:
            listed = "; ".join(f'"{i.value}"' for i in uncovered[:4])
            question = FollowUpQuestion(
                field="pending_documentation",
                reason="pending",
                question=f"Your records mention documents that are still pending: {listed}. Have you received any of these?",
                citations=[c.chunk_id for i in uncovered for c in i.citations],
            )
        return field, question
