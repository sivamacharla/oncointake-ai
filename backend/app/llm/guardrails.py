"""Output guardrails for model-written statements and questions.

Checks, in order: structure (Pydantic), injection echo, clinical advice, citation validity
(ids must be this patient's retrieved, non-quarantined records), abstention on missing fields,
disclosure of conflicts, and unsupported-claim detection.

Unsupported-claim detection is a lexical heuristic: it pulls checkable clinical terms out of a
statement (stage numerals, biomarker names, sites, histologies, treatment types, result words,
dates, quantities) and requires each to appear in the cited records. It catches invented values
for known term types. It cannot judge paraphrased claims made of terms it does not know.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from ..models import RESOLVED_STATUSES, Chunk, FieldName, GuardrailRejection, GuardrailReport, IntakeResult
from ..onboarding.extract import HISTOLOGIES, MARKERS, SITES, STAGE_RE, normalize_stage
from ..safety import detect_injection


# ---------------------------------------------------------------- structured output schema
class LLMStatementIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    field: FieldName
    text: str = Field(min_length=1, max_length=600)
    citations: list[str] = Field(default_factory=list, max_length=8)


class LLMQuestionIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    field: FieldName
    question: str = Field(min_length=5, max_length=400)
    citations: list[str] = Field(default_factory=list, max_length=8)


class LLMIntakeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statements: list[LLMStatementIn] = Field(max_length=30)
    follow_up_questions: list[LLMQuestionIn] = Field(default_factory=list, max_length=12)


# ---------------------------------------------------------------- vocabularies
ABSTENTION_RE = re.compile(
    r"\b(not documented|no (?:[a-z-]+ ){0,3}(?:records?|documentation|reports?|information|results?)\b|"
    r"not (?:found|available|on file|recorded|stated)|"
    r"unavailable|unknown|could not find|none (?:found|identified)|is pending|are pending)\b",
    re.I,
)
ADVICE_RE = re.compile(
    r"\b(recommend\w*|you should|should (?:start|stop|take|receive|consider|begin|undergo)|we suggest|"
    r"advis(?:e|ed|able)|prognosis|survival|life expectancy|curable|cure|best treatment|"
    r"treatment plan for you|likely (?:has|to have)|probably (?:has|is))\b",
    re.I,
)
CONFLICT_DISCLOSURE_RE = re.compile(r"\b(conflict\w*|disagree\w*|differ\w*|inconsistent|discrepan\w*|vs\.?|versus|both)\b", re.I)
MARKER_RE = re.compile(rf"(?<![A-Za-z0-9])({MARKERS})(?![A-Za-z0-9])")
EXTRA_VOCAB = [
    ("chemotherapy", r"\bchemotherapy\b"),
    ("chemoimmunotherapy", r"\bchemoimmunotherapy\b"),
    ("immunotherapy", r"(?<!chemo)immunotherapy\b"),
    ("radiation", r"\bradiation\b|\bradiotherapy\b"),
    ("colectomy", r"\bcolectomy\b"),
    ("mastectomy", r"\bmastectomy\b"),
    ("lumpectomy", r"\blumpectomy\b"),
    ("metastatic", r"\bmetasta\w*"),
    ("positive", r"\bpositive\b"),
    ("negative", r"\bnegative\b"),
    ("mutation detected", r"\bmutation detected\b"),
    ("stable", r"\bstable\b"),
    ("liver", r"\bliver\b|\bhepatic\b"),
    ("bone", r"\bbone\b"),
    ("brain", r"\bbrain\b"),
    ("remission", r"\bremission\b"),
    ("recurrence", r"\brecurr\w*"),
]
VOCAB = [(n, re.compile(p, re.I)) for n, p in SITES + HISTOLOGIES + EXTRA_VOCAB]
LITERAL_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?\s?(?:%|percent|mg|cm|cycles?)\b", re.I)


def claim_terms(text: str) -> set[tuple[str, str]]:
    terms: set[tuple[str, str]] = set()
    for m in STAGE_RE.finditer(text):
        terms.add(("stage", normalize_stage(m.group(1), m.group(2))))
    for m in MARKER_RE.finditer(text):
        terms.add(("marker", m.group(1)))
    for name, pattern in VOCAB:
        if pattern.search(text):
            terms.add(("term", name))
    for m in LITERAL_RE.finditer(text):
        terms.add(("literal", re.sub(r"\s+", " ", m.group(0).lower())))
    return terms


def is_supported(term: tuple[str, str], evidence: str) -> bool:
    kind, value = term
    if kind == "stage":
        return any(normalize_stage(m.group(1), m.group(2)) == value for m in STAGE_RE.finditer(evidence))
    if kind == "marker":
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", evidence))
    if kind == "term":
        pattern = next(p for n, p in VOCAB if n == value)
        return bool(pattern.search(evidence))
    return value in re.sub(r"\s+", " ", evidence.lower())


# ---------------------------------------------------------------- context & checks
@dataclass
class GuardrailContext:
    patient_id: str
    allowed_ids: set[str]
    evidence: dict[str, str]
    status: dict[str, str]
    all_text: str = ""
    known_foreign_ids: set[str] = field(default_factory=set)


def build_context(intake: IntakeResult, chunks: list[Chunk]) -> GuardrailContext:
    evidence = {c.chunk_id: f"{c.title} {c.date or ''} {c.section} {c.text}" for c in chunks if not c.flags}
    return GuardrailContext(
        patient_id=intake.patient_id,
        allowed_ids=set(evidence),
        evidence=evidence,
        status={f.field: f.record_status for f in intake.fields},
        all_text="\n".join(evidence.values()),
    )


def check_statement(field_name: str, text: str, citations: list[str], ctx: GuardrailContext) -> list[str]:
    reasons: list[str] = []
    if detect_injection(text):
        reasons.append("echoes_injection_text")
    if ADVICE_RE.search(text):
        reasons.append("clinical_advice")
    bad = [c for c in citations if c not in ctx.allowed_ids]
    if bad:
        reasons.append("invalid_citation")
    status = ctx.status.get(field_name, "missing")
    terms = claim_terms(text)
    if status == "missing":
        if terms:
            reasons.append("unsupported_claim_for_missing_field")
        elif not ABSTENTION_RE.search(text):
            reasons.append("missing_field_without_abstention")
        return reasons
    if not citations and status not in ("none_identified",):
        reasons.append("missing_citation")
    evidence = " ".join(ctx.evidence[c] for c in citations if c in ctx.evidence)
    unsupported = sorted(f"{k}:{v}" for k, v in terms if not is_supported((k, v), evidence))
    if unsupported:
        reasons.append("unsupported_claim (" + ", ".join(unsupported) + ")")
    if status == "conflict" and not CONFLICT_DISCLOSURE_RE.search(text):
        reasons.append("conflict_not_disclosed")
    return reasons


def check_question(field_name: str, question: str, citations: list[str], ctx: GuardrailContext) -> list[str]:
    reasons: list[str] = []
    if ctx.status.get(field_name) in RESOLVED_STATUSES:
        reasons.append("question_for_resolved_field")
    if not question.rstrip().endswith("?"):
        reasons.append("not_a_question")
    if ADVICE_RE.search(question):
        reasons.append("clinical_advice")
    if detect_injection(question):
        reasons.append("echoes_injection_text")
    if any(c not in ctx.allowed_ids for c in citations):
        reasons.append("invalid_citation")
    unsupported = sorted(f"{k}:{v}" for k, v in claim_terms(question) if not is_supported((k, v), ctx.all_text))
    if unsupported:
        reasons.append("unsupported_claim (" + ", ".join(unsupported) + ")")
    return reasons


def validate_output(output: LLMIntakeOutput, ctx: GuardrailContext) -> tuple[list[LLMStatementIn], list[LLMQuestionIn], GuardrailReport]:
    report = GuardrailReport()
    statements: list[LLMStatementIn] = []
    questions: list[LLMQuestionIn] = []
    for st in output.statements:
        report.checked += 1
        reasons = check_statement(st.field, st.text, st.citations, ctx)
        if reasons:
            report.rejected.append(GuardrailRejection(kind="statement", field=st.field, text=st.text, reasons=reasons))
        else:
            statements.append(st)
    asked: set[str] = set()
    for q in output.follow_up_questions:
        report.checked += 1
        reasons = check_question(q.field, q.question, q.citations, ctx)
        if q.field in asked and not reasons:
            reasons = ["duplicate_question_for_field"]
        if reasons:
            report.rejected.append(GuardrailRejection(kind="question", field=q.field, text=q.question, reasons=reasons))
        else:
            asked.add(q.field)
            questions.append(q)
    report.accepted = len(statements) + len(questions)
    return statements, questions, report
