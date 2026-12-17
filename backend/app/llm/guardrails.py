"""Output guardrails for model-written statements and questions.

Checks, in order: structure (Pydantic), injection echo, clinical advice, citation validity
(ids must be this patient's retrieved, non-quarantined records), abstention on missing fields,
disclosure of conflicts, and unsupported-claim detection.

Support is checked against the CITED records only, field by field, in layers:

1. Citations must be this patient's retrieved, non-quarantined chunks, and each cited chunk must be
   about the statement's field (a stage statement cannot cite a biomarker line).
2. Checkable clinical terms (stage numerals, markers, sites, histologies, treatments, result words,
   dates, quantities) must appear in the cited text.
3. Polarity: a term the statement asserts must be asserted the same way in the evidence. "Stage IV
   is confirmed" is unsupported by "Stage IV was ruled out"; a patient claim is unsupported by a
   family-history mention. Uses the same assertion rules as extraction.
4. Value relations: "EGFR: positive" needs EGFR itself to be positive in the evidence, not EGFR
   negative next to some other positive marker.
5. Extractive coverage: the statement's content words must come from the cited text (at most a
   quarter may be new). Words the checker cannot verify count as unsupported, so vague or
   embellished statements ("tolerated well", "aggressive") are rejected and the deterministic,
   quoted statement is used instead.
6. Missing fields: every sentence must be an abstention. Conflicts: the statement must say that
   records disagree and name every conflicting value.

These are deterministic heuristics, not entailment. They can reject a correct paraphrase (the
deterministic fallback then applies) and cannot catch a fabricated claim built only from words
that are in the cited text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from ..models import RESOLVED_STATUSES, Chunk, FieldName, GuardrailRejection, GuardrailReport, IntakeResult
from ..onboarding.assertions import assess
from ..onboarding.extract import (
    CANCER_RE,
    HISTOLOGIES,
    MARKER_NAME_RE,
    PENDING_RE,
    SITES,
    STAGE_RE,
    TX_TERM_RE,
    find_markers,
    normalize_stage,
    sentences,
)
from ..retrieval.text import STOPWORDS, TOKEN_RE, stem, tokenize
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
MARKER_RE = MARKER_NAME_RE  # 'egfr' and 'EGFR' are the same marker; lower-case er/pr only on a 'marker:' line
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
    ("abnormal", r"\babnormal\b"),
    ("normal", r"\bnormal\b"),
    ("elevated", r"\belevated\b"),
    ("equivocal", r"\bequivocal\b"),
    ("amplified", r"\bamplified\b"),
]
VOCAB = [(n, re.compile(p, re.I)) for n, p in SITES + HISTOLOGIES + EXTRA_VOCAB]
LITERAL_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?\s?(?:%|percent|mg|cm|cycles?)\b", re.I)


def claim_terms(text: str) -> set[tuple[str, str]]:
    terms: set[tuple[str, str]] = set()
    for m in STAGE_RE.finditer(text):
        terms.add(("stage", normalize_stage(m.group(1), m.group(2))))
    for name, _, _ in find_markers(text):
        terms.add(("marker", name))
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
        return any(name == value for name, _, _ in find_markers(evidence))
    if kind == "term":
        pattern = next(p for n, p in VOCAB if n == value)
        return bool(pattern.search(evidence))
    return value in re.sub(r"\s+", " ", evidence.lower())


# ---------------------------------------------------------------- polarity (assertion) checks
# Terms whose polarity (affirmed / negated / uncertain, patient / family) is compared.
ASSERTED_TERMS = {n for n, _ in SITES + HISTOLOGIES} | {
    "chemotherapy", "chemoimmunotherapy", "immunotherapy", "radiation", "colectomy", "mastectomy", "lumpectomy",
    "metastatic", "remission", "recurrence",
}


def _mentions(pattern: re.Pattern[str], text: str, normalize=None) -> dict[str, set[tuple[str, str]]]:
    """{term value: {(status, subject), ...}} for every mention of the pattern."""
    out: dict[str, set[tuple[str, str]]] = {}
    for sentence in sentences(text):
        for m in pattern.finditer(sentence):
            key = normalize(m) if normalize else "*"
            a = assess(sentence, m.start(), m.end())
            out.setdefault(key, set()).add((a.status, a.subject))
    return out


def _stage_key(m: re.Match[str]) -> str:
    return normalize_stage(m.group(1), m.group(2))


def _compatible(claimed: set[tuple[str, str]], evidence: set[tuple[str, str]]) -> bool:
    """The statement may not assert more strongly than the evidence (hedging is allowed)."""
    for status, subject in claimed:
        if status == "hypothetical":
            continue
        allowed = {"affirmed"} if status == "affirmed" else {"negated"} if status == "negated" else {"affirmed", "uncertain"}
        if not any(s in allowed and subj == subject for s, subj in evidence):
            return False
    return True


def polarity_mismatches(text: str, evidence: str) -> list[str]:
    bad: list[str] = []
    claimed, backed = _mentions(STAGE_RE, text, _stage_key), _mentions(STAGE_RE, evidence, _stage_key)
    for stage, how in claimed.items():
        if stage in backed and not _compatible(how, backed[stage]):
            bad.append(f"stage:{stage}")
    for name, pattern in VOCAB:
        if name not in ASSERTED_TERMS or not pattern.search(text) or not pattern.search(evidence):
            continue
        if not _compatible(_mentions(pattern, text).get("*", set()), _mentions(pattern, evidence).get("*", set())):
            bad.append(f"term:{name}")
    return bad


# ---------------------------------------------------------------- marker -> result relations
RESULT_CLASSES = [
    (r"not detected|no mutations?(?: detected)?|not amplified|wild[- ]type|negative|neg", "negative"),
    (r"mutations? detected|detected|mutated|amplified|overexpressed|positive|pos", "positive"),
    (r"microsatellite stable|stable|mss", "stable"),
    (r"msi[- ]h(?:igh)?|high", "high"),
    (r"low", "low"),
    (r"equivocal|indeterminate", "equivocal"),
    (r"pending|sent out|awaiting|not yet (?:available|resulted)", "pending"),
    (r"unknown|unavailable|not available|not tested|not performed", "unknown"),
]
RESULT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(f"(?P<r{i}>{p})" for i, (p, _) in enumerate(RESULT_CLASSES)) + r")(?![A-Za-z0-9])", re.I
)
RESULT_BEFORE_RE = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(p for p, _ in RESULT_CLASSES) + r")\s+for\s+$", re.I)


def _result_class(m: re.Match[str]) -> str:
    return next(RESULT_CLASSES[int(k[1:])][1] for k, v in m.groupdict().items() if v)


def marker_results(text: str) -> dict[str, set[str]]:
    """Which result each marker is given: 'EGFR: negative', 'HER2-positive', 'positive for ER'."""
    out: dict[str, set[str]] = {}
    for sentence in re.split(r"[.;\n]", text):
        markers = find_markers(sentence)
        for i, (name, start, end) in enumerate(markers):
            stop = markers[i + 1][1] if i + 1 < len(markers) else len(sentence)
            window = sentence[end:stop]
            r = RESULT_RE.search(window)
            if r and len(re.findall(r"[A-Za-z0-9]+", window[: r.start()])) <= 3:
                out.setdefault(name, set()).add(_result_class(r))
                continue
            b = RESULT_BEFORE_RE.search(sentence[max(0, start - 40) : start])
            if b:
                inner = RESULT_RE.search(b.group(1))
                if inner:
                    out.setdefault(name, set()).add(_result_class(inner))
    return out


def relation_mismatches(text: str, evidence: str) -> list[str]:
    """Marker results the evidence does not back. When the evidence gives the marker its own result,
    the claim must match it. When it does not (a panel listed once, with one status line), the
    claimed result must at least be stated in the cited text."""
    backed = marker_results(evidence)
    stated = {_result_class(m) for m in RESULT_RE.finditer(evidence)}
    bad = []
    for marker, results in marker_results(text).items():
        given = backed.get(marker)
        if (given and not results & given) or (not given and not results & stated):
            bad.append(f"{marker}: {'/'.join(sorted(results))}")
    return bad


# ---------------------------------------------------------------- field relevance & coverage
FIELD_RELEVANCE = {
    "diagnosis": re.compile(rf"{CANCER_RE.pattern}|\bdiagnos|\bpatholog", re.I),
    "stage": re.compile(r"\bstag(?:e|ing)\b|\bTNM\b|\bT[0-4][a-c]?N[0-3]", re.I),
    "treatment_history": re.compile(rf"{TX_TERM_RE.pattern}|\b(?:treatment|therapy|regimen|medication|cycles?)\b", re.I),
    "biomarkers": re.compile(rf"{MARKER_RE.pattern}|\b(?:biomarkers?|molecular|genomic|mutations?|panel|sequencing)\b", re.I),
    "patient_goals": re.compile(r"GOAL|\b(?:goals?|wants?|hopes?|wish(?:es)?|would like|understand|questions?|concerns?)\b", re.I),
    "pending_documentation": PENDING_RE,
}


def field_relevant(field_name: str, evidence: str) -> bool:
    pattern = FIELD_RELEVANCE.get(field_name)
    return bool(pattern is None or pattern.search(evidence))


NUMBER_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
# Words that frame a statement ("the report lists ...") rather than claim something checkable.
FRAMING = frozenset(
    tokenize(
        """patient patients record records report reports document documents documented documentation list lists listed show
        shows showed state states stated say says said note notes noted describe describes described mention mentions mentioned
        indicate indicates indicated include includes included contain contains available file according per also recorded
        conflict conflicts conflicting disagree disagrees disagreement differ differs different inconsistent discrepancy versus vs
        system choose between pending incomplete identified retrieved found confirmed confirm verified user diagnosis stage
        treatment history biomarker biomarkers goal goals undated information detail details evidence
        consult consultation referral letter note intake form visit clinic lab laboratory chart oncologist physician provider
        one another other both each either"""
    )
)
MAX_UNCOVERED = 0.25  # share of a statement's content words that may be absent from the cited text


def _content_words(text: str) -> dict[str, str]:
    """A statement's content tokens, each mapped to the first word it came from (for messages)."""
    words: dict[str, str] = {}
    for word in TOKEN_RE.findall(text.lower()):
        if word in STOPWORDS:
            continue
        token = stem(word)
        if token not in FRAMING:
            words.setdefault(NUMBER_WORDS.get(token, token), word)
    return words


def _root(token: str) -> str:
    return token[:6]  # "completed"/"complete", "diagnosed"/"diagnosis"


def coverage_gaps(text: str, evidence: str) -> tuple[list[str], int]:
    backed = {_root(NUMBER_WORDS.get(t, t)) for t in tokenize(evidence)}
    content = _content_words(text)
    return [word for token, word in content.items() if _root(token) not in backed], len(content)


# ---------------------------------------------------------------- context & checks
@dataclass
class GuardrailContext:
    patient_id: str
    allowed_ids: set[str]
    evidence: dict[str, str]
    status: dict[str, str]
    all_text: str = ""
    known_foreign_ids: set[str] = field(default_factory=set)
    conflict_values: dict[str, list[str]] = field(default_factory=dict)  # field -> each conflicting value


def build_context(intake: IntakeResult, chunks: list[Chunk]) -> GuardrailContext:
    evidence = {c.chunk_id: f"{c.title} {c.date or ''} {c.section} {c.text}" for c in chunks if not c.flags}
    return GuardrailContext(
        patient_id=intake.patient_id,
        allowed_ids=set(evidence),
        evidence=evidence,
        status={f.field: f.record_status for f in intake.fields},
        all_text="\n".join(evidence.values()),
        conflict_values={a.field: [v.value for v in a.values] for a in intake.conflicts},
    )


def _derived_conflict_values(field_name: str, evidence: str) -> list[str]:
    """When the context does not list the conflicting values, recover them from the cited text."""
    if field_name == "stage":
        stages = [s for s, how in _mentions(STAGE_RE, evidence, _stage_key).items() if any(st == "affirmed" for st, _ in how)]
        return [f"Stage {s}" for s in sorted(stages)]
    if field_name == "biomarkers":
        return [f"{marker} {r}" for marker, results in marker_results(evidence).items() if len(results) > 1 for r in sorted(results)]
    return []


def undisclosed_conflict_values(text: str, values: list[str]) -> list[str]:
    """Conflicting values the statement leaves out. A value counts as named when a term or word
    that sets it apart from the other conflicting values appears in the statement."""
    if len(values) < 2:
        return []
    stmt_terms, stmt_words = claim_terms(text), set(tokenize(text))
    missing = []
    for i, value in enumerate(values):
        others = [v for j, v in enumerate(values) if j != i]
        own_terms = claim_terms(value) - set().union(*(claim_terms(o) for o in others))
        if own_terms:
            if not own_terms & stmt_terms:
                missing.append(value)
            continue
        own_words = set(tokenize(value)) - set().union(*(set(tokenize(o)) for o in others))
        if own_words and not own_words & stmt_words:
            missing.append(value)
    return missing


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
        parts = list(sentences(text))
        abstaining = [p for p in parts if ABSTENTION_RE.search(p)]
        if terms:
            reasons.append("unsupported_claim_for_missing_field")
        elif not abstaining:
            reasons.append("missing_field_without_abstention")
        elif len(abstaining) < len(parts):  # "No records found. Result is abnormal."
            reasons.append("claim_beside_abstention")
        return reasons
    if not citations and status not in ("none_identified",):
        reasons.append("missing_citation")
    cited = [c for c in citations if c in ctx.evidence]
    evidence = " ".join(ctx.evidence[c] for c in cited)
    off_field = [c for c in cited if not field_relevant(field_name, ctx.evidence[c])]
    if off_field:
        reasons.append("invalid_citation_for_field (" + ", ".join(off_field) + ")")
    unsupported = sorted(f"{k}:{v}" for k, v in terms if not is_supported((k, v), evidence))
    if unsupported:
        reasons.append("unsupported_claim (" + ", ".join(unsupported) + ")")
    elif cited:  # every checkable term is present; now check what the statement says about them
        flipped = polarity_mismatches(text, evidence)
        if flipped:
            reasons.append("unsupported_polarity (" + ", ".join(flipped) + ")")
        wrong_values = relation_mismatches(text, evidence)
        if wrong_values:
            reasons.append("unsupported_value_relation (" + ", ".join(wrong_values) + ")")
        gaps, total = coverage_gaps(text, evidence)
        if gaps and len(gaps) / total > MAX_UNCOVERED:
            reasons.append("unsupported_content (" + ", ".join(gaps[:6]) + ")")
    if status == "conflict":
        if not CONFLICT_DISCLOSURE_RE.search(text):
            reasons.append("conflict_not_disclosed")
        values = ctx.conflict_values.get(field_name) or _derived_conflict_values(field_name, evidence)
        left_out = undisclosed_conflict_values(text, values)
        if left_out:
            reasons.append("conflict_values_incomplete (" + "; ".join(left_out) + ")")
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
    elif any(not field_relevant(field_name, ctx.evidence[c]) for c in citations if c in ctx.evidence):
        reasons.append("invalid_citation_for_field")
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
