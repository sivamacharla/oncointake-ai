"""Evidence-grounded summary generation.

Modes:
  deterministic_offline   rule-based statements built from extracted values. No model is called.
  llm                     model-written statements and questions that passed every guardrail. Fields
                          the model skipped, or whose items were rejected, are backfilled from the
                          deterministic output and marked origin="deterministic".
  deterministic_fallback  an LLM was requested but was unavailable, timed out, returned invalid
                          output, or had most items rejected. The reason is reported.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict

from pydantic import ValidationError

from ..config import Settings
from ..knowledge import KnowledgeBase
from ..logging_setup import get_logger, log_event
from ..models import FollowUpQuestion, GeneratedSummary, GuardrailReport, IntakeField, IntakeResult, SummaryStatement
from .guardrails import LLMIntakeOutput, build_context, validate_output
from .prompts import SYSTEM_PROMPT, build_user_prompt, context_chunks
from .providers import LLMError, LLMProvider

log = get_logger("generator")
REJECTION_FALLBACK_RATIO = 0.5


def deterministic_statement(field: IntakeField) -> SummaryStatement:
    label = field.label
    if field.correction:
        return SummaryStatement(
            field=field.field,
            text=f'{label}: confirmed by the user as "{field.correction.value}" (not verified against records).',
        )
    if field.status == "missing":
        return SummaryStatement(field=field.field, text=f"{label}: not documented in the available records.")
    if field.status == "none_identified":
        return SummaryStatement(field=field.field, text="No pending documentation was identified in the retrieved records.")
    if field.status == "conflict":
        parts = [f"{v.value} ({v.citations[0].title}, {v.citations[0].date or 'undated'})" for v in field.values if v.citations]
        cites = [c.chunk_id for v in field.values for c in v.citations]
        return SummaryStatement(
            field=field.field,
            text=f"Records conflict on {label.lower()}: " + " vs ".join(parts) + ". This system does not choose between them.",
            citations=list(dict.fromkeys(cites)),
        )
    if field.status == "pending":
        cites = [c.chunk_id for v in field.values + field.pending_items for c in v.citations]
        documented = f"Documented: {field.values[0].value} " if field.values else ""
        pending = "; ".join(p.value for p in field.pending_items)
        return SummaryStatement(field=field.field, text=f"{label}: {documented}Pending or incomplete: {pending}", citations=list(dict.fromkeys(cites)))
    first, rest = field.values[0], field.values[1:]
    text = f"{label}: {first.value}"
    if rest:
        text += " Also recorded: " + "; ".join(v.value for v in rest)
    cites = [c.chunk_id for v in field.values for c in v.citations]
    return SummaryStatement(field=field.field, text=text, citations=list(dict.fromkeys(cites)))


class SummaryGenerator:
    def __init__(self, settings: Settings, kb: KnowledgeBase, provider: LLMProvider | None):
        self.settings = settings
        self.kb = kb
        self.provider = provider
        self._cache: OrderedDict[str, GeneratedSummary] = OrderedDict()
        self._lock = threading.Lock()
        self.llm_calls_saved = 0

    @property
    def llm_available(self) -> bool:
        return self.provider is not None

    def generate(self, intake: IntakeResult, mode: str = "offline") -> GeneratedSummary:
        started = time.perf_counter()
        statements = [deterministic_statement(f) for f in intake.fields]
        if mode != "llm":
            return GeneratedSummary(
                patient_id=intake.patient_id,
                generation_mode="deterministic_offline",
                provider="offline-deterministic",
                statements=statements,
                follow_up_questions=intake.follow_up_questions,
                latency_ms=_ms(started),
                note="Rule-based summary built directly from extracted record text. No language model was called.",
            )
        if self.provider is None:
            return self._fallback(intake, statements, "llm_not_configured", started)

        chunks = context_chunks(intake, self.kb.chunks, self.settings.llm_max_context_chunks)
        user_prompt = build_user_prompt(intake, chunks)
        cache_key = hashlib.sha256(f"{self.provider.model}\n{SYSTEM_PROMPT}\n{user_prompt}".encode()).hexdigest()
        with self._lock:
            if cache_key in self._cache:
                self.llm_calls_saved += 1
                cached = self._cache[cache_key].model_copy(update={"cached": True, "latency_ms": _ms(started)})
                return cached

        try:
            raw = self.provider.generate_json(SYSTEM_PROMPT, user_prompt)
        except LLMError as exc:
            return self._fallback(intake, statements, f"llm_{exc.kind}: {exc}", started)
        try:
            parsed = LLMIntakeOutput.model_validate(raw)
        except ValidationError as exc:
            return self._fallback(intake, statements, f"invalid_structured_output: {exc.error_count()} validation error(s)", started)

        ctx = build_context(intake, chunks)
        accepted_statements, accepted_questions, report = validate_output(parsed, ctx)
        if report.checked and len(report.rejected) / report.checked > REJECTION_FALLBACK_RATIO:
            return self._fallback(intake, statements, "guardrail_rejections: most model output failed validation", started, report)

        corrected = {f.field for f in intake.fields if f.correction}
        final: list[SummaryStatement] = []
        covered: set[str] = set()
        for st in accepted_statements:
            if st.field in corrected or st.field in covered:
                continue
            covered.add(st.field)
            final.append(SummaryStatement(field=st.field, text=st.text, citations=st.citations, origin="llm"))
        for st in statements:
            if st.field not in covered:
                final.append(st)
                report.backfilled += 1
        order = [f.field for f in intake.fields]
        final.sort(key=lambda s: order.index(s.field))

        needed = {q.field: q for q in intake.follow_up_questions}
        out_questions: list[FollowUpQuestion] = []
        for q in accepted_questions:
            if q.field in needed and q.field not in {x.field for x in out_questions}:
                out_questions.append(
                    FollowUpQuestion(field=q.field, reason=needed[q.field].reason, question=q.question, citations=q.citations, origin="llm")
                )
        for field_name, q in needed.items():
            if field_name not in {x.field for x in out_questions}:
                out_questions.append(q)
                report.backfilled += 1

        result = GeneratedSummary(
            patient_id=intake.patient_id,
            generation_mode="llm",
            provider=self.provider.name,
            model=self.provider.model,
            statements=final,
            follow_up_questions=out_questions,
            guardrails=report,
            latency_ms=_ms(started),
            note="Model-written items passed citation, support, abstention and safety checks. Items marked deterministic were backfilled.",
        )
        if self.settings.llm_cache_size > 0:  # 0 disables the response cache
            with self._lock:
                self._cache[cache_key] = result
                while len(self._cache) > self.settings.llm_cache_size:
                    self._cache.popitem(last=False)
        return result

    def _fallback(
        self, intake: IntakeResult, statements: list[SummaryStatement], reason: str, started: float, report: GuardrailReport | None = None
    ) -> GeneratedSummary:
        log_event(log, "llm_fallback", patient_id=intake.patient_id, reason=reason)
        return GeneratedSummary(
            patient_id=intake.patient_id,
            generation_mode="deterministic_fallback",
            provider="offline-deterministic",
            model=getattr(self.provider, "model", None),
            statements=statements,
            follow_up_questions=intake.follow_up_questions,
            guardrails=report or GuardrailReport(),
            fallback_reason=reason,
            latency_ms=_ms(started),
            note="An LLM summary was requested but could not be used, so the deterministic summary is shown.",
        )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
