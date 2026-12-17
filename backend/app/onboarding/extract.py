"""Deterministic, conservative field extraction from retrieved chunks.

Rules quote record text verbatim and never infer a value that is not written down. They are
deliberately narrow: a missed value becomes a follow-up question, which is safer than a guess.

Every mention is passed through the assertion rules in assertions.py first. Negated ("Stage IV
was ruled out"), uncertain ("possible lung cancer"), hypothetical ("if stage III is confirmed")
and family-history mentions ("mother diagnosed with breast cancer") are not patient facts and
produce no value.

Finding kinds:
  value        a documented fact about the patient
  pending      a result or record that is awaited (ordered, sent out, requested, to follow)
  unavailable  the record says the information is unknown, unavailable or not documented
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from ..models import Chunk
from .assertions import assess, assess_sentence_uncertainty

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


@dataclass(frozen=True)
class Finding:
    field: str
    kind: Literal["value", "pending", "unavailable"]
    value: str  # text shown to the user
    key: str  # groups identical values for display
    category: str | None  # what conflict detection compares
    quote: str  # exact text from the chunk
    chunk: Chunk
    # What a pending/unavailable item is about (e.g. the biomarkers it names). A later result only
    # supersedes a pending item about the same subject. Empty = the whole field.
    subjects: frozenset[str] = frozenset()


def sentences(text: str) -> Iterator[str]:
    for line in text.split("\n"):
        for sentence in SENTENCE_SPLIT.split(line.strip()):
            if sentence.strip():
                yield sentence.strip()


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


PENDING_RE = re.compile(
    r"\b(pending|awaiting|ordered|sent out|not yet (?:available|resulted|received|reported)|in process|"
    r"reported separately|to follow|requested)\b",
    re.I,
)
# The awaited item has arrived: "The requested report has been received."
COMPLETED_RE = re.compile(
    r"\b(?:has|have|had) (?:now |since |already )?been (?:received|completed|resulted|reported|finalized|returned|"
    r"reviewed|filed|scanned|uploaded)\b|\b(?:was|were|is|are) (?:now )?(?:received|completed|resulted|finalized|"
    r"returned|on file)\b|\bnow (?:available|on file)\b|\b(?:received|resulted|completed|finalized) on\b",
    re.I,
)
# "No results are pending." / "nothing outstanding"
NO_PENDING_RE = re.compile(
    r"\b(?:no|nothing|none)\b[^.;]{0,30}\b(?:pending|outstanding|awaited|to follow)\b|\bnot pending\b|"
    r"\bno longer pending\b",
    re.I,
)
UNAVAILABLE_RE = re.compile(
    r"\b(unknown|unavailable|not available|not documented|not recorded|not reported|not stated|not provided|"
    r"not tested|not performed|not done|no result|insufficient(?: tissue| sample)?|quantity not sufficient|qns|"
    r"failed|cancell?ed|n/?a)\b",
    re.I,
)
CLAUSE_SPLIT = re.compile(r";|\b(?:but|however|although|whereas)\b", re.I)


def clauses(sentence: str) -> list[str]:
    return [c.strip() for c in CLAUSE_SPLIT.split(sentence) if c.strip()]


def is_pending(text: str) -> bool:
    """An awaited item that has not arrived. Checked clause by clause."""
    for clause in clauses(text):
        if NO_PENDING_RE.search(clause):
            continue
        m = PENDING_RE.search(clause)
        if not m or COMPLETED_RE.search(clause):
            continue
        if assess(clause, m.start(), m.end()).subject != "patient":
            continue
        return True
    return False

# ---------------------------------------------------------------- diagnosis
CANCER_RE = re.compile(
    r"\b(carcinomas?|adenocarcinomas?|cancers?|lymphomas?|leukemias?|sarcomas?|melanomas?|myelomas?|malignan\w*|neoplasms?)\b",
    re.I,
)
DIAGNOSIS_SECTION = re.compile(r"\bDIAGNOS[IE]S\b|\bIMPRESSION\b|\bASSESSMENT\b")
DIAGNOSIS_WORD = re.compile(r"\bdiagnos(?:is|ed|es)\b", re.I)
NEGATED_RE = re.compile(r"\b(no evidence of|negative for|ruled out|rule out|free of|without evidence)\b", re.I)

SITES = [
    ("breast", r"\bbreast\b"),
    ("lung", r"\blung\b|\bpulmonary\b"),
    ("colorectal", r"\bcolon\b|\bcolorectal\b|\brect(?:al|um)\b|\bsigmoid\b"),
    ("ovary", r"\bovar(?:y|ian)\b"),
    ("pancreas", r"\bpancrea"),
    ("lymphoma", r"\blymphoma\b"),
    ("prostate", r"\bprostat"),
    ("melanoma", r"\bmelanoma\b"),
]
HISTOLOGIES = [
    ("non-small cell", r"non-small[- ]cell"),
    ("small cell", r"(?<!non-)\bsmall[- ]cell"),
    ("ductal", r"\bductal\b"),
    ("lobular", r"\blobular\b"),
    ("serous", r"\bserous\b"),
    ("endometrioid", r"\bendometrioid\b"),
    ("squamous", r"\bsquamous\b"),
    ("adenocarcinoma", r"\badenocarcinoma\b"),
    ("large b-cell", r"\blarge b-cell\b"),
]


def diagnosis_profile(text: str) -> tuple[frozenset[str], frozenset[str]]:
    low = text.lower()
    sites = frozenset(name for name, pat in SITES if re.search(pat, low))
    hist = frozenset(name for name, pat in HISTOLOGIES if re.search(pat, low))
    return sites, hist


def profiles_conflict(a: str, b: str) -> bool:
    """Two diagnosis statements conflict when both name a primary site or a histology and they share none.

    'Breast cancer' and 'invasive ductal carcinoma of the left breast' are compatible (one is more
    specific). 'Serous carcinoma of the ovary' and 'endometrioid carcinoma of the ovary' conflict.
    """
    sa, ha = diagnosis_profile(a)
    sb, hb = diagnosis_profile(b)
    if sa and sb and not (sa & sb):
        return True
    return bool(ha and hb and not (ha & hb))


def extract_diagnosis(chunk: Chunk) -> Iterator[Finding]:
    in_section = bool(DIAGNOSIS_SECTION.search(chunk.section))
    for s in sentences(chunk.text):
        mentions = list(CANCER_RE.finditer(s))
        if not mentions or NEGATED_RE.search(s):
            continue
        if not (in_section or DIAGNOSIS_WORD.search(s)):
            continue
        if assess_sentence_uncertainty(s, DIAGNOSIS_WORD):  # "...; diagnosis not confirmed."
            continue
        if not any(assess(s, m.start(), m.end(), section=chunk.section).is_patient_fact for m in mentions):
            continue
        yield Finding("diagnosis", "value", s, _key(s), s, s, chunk)


# ---------------------------------------------------------------- stage
STAGE_RE = re.compile(r"\bstage\s+(IV|III|II|I|0|[1-4])([ABC])?(?![A-Za-z0-9])", re.I)
STAGE_PENDING = re.compile(
    r"\bstag(?:e|ing)\b[^.]*?\b(pending|in progress|not yet (?:determined|complete|available)|awaiting|to be determined|incomplete)\b",
    re.I,
)
STAGE_WORD = re.compile(r"\bstag(?:e|ing)\b", re.I)
_DIGIT_TO_ROMAN = {"1": "I", "2": "II", "3": "III", "4": "IV"}


def normalize_stage(numeral: str, letter: str | None) -> str:
    roman = _DIGIT_TO_ROMAN.get(numeral, numeral.upper())
    return roman + (letter.upper() if letter else "")


def stages_conflict(a: str, b: str) -> bool:
    """'II' vs 'IIA' are compatible; 'II' vs 'III' or 'IIA' vs 'IIB' conflict."""
    ma = re.fullmatch(r"(IV|III|II|I|0)([ABC]?)", a)
    mb = re.fullmatch(r"(IV|III|II|I|0)([ABC]?)", b)
    if not ma or not mb:
        return a != b
    if ma.group(1) != mb.group(1):
        return True
    return bool(ma.group(2) and mb.group(2) and ma.group(2) != mb.group(2))


def extract_stage(chunk: Chunk) -> Iterator[Finding]:
    for s in sentences(chunk.text):
        doubted = assess_sentence_uncertainty(s, STAGE_WORD)
        for m in STAGE_RE.finditer(s):
            if doubted or not assess(s, m.start(), m.end(), section=chunk.section).is_patient_fact:
                continue  # "Stage IV was ruled out", "If stage III is confirmed", "possible stage II"
            stage = normalize_stage(m.group(1), m.group(2))
            yield Finding("stage", "value", f"Stage {stage}", stage, stage, s, chunk)
        pend = STAGE_PENDING.search(s)
        if pend and assess(s, pend.start(), pend.end(), section=chunk.section).subject == "patient":
            yield Finding("stage", "pending", s, _key(s), None, s, chunk)
        # "The stage is unknown." yields nothing: the field is reported missing and a question is asked.


# ---------------------------------------------------------------- treatment history
TX_SECTION = re.compile(r"TREATMENT|THERAPY|HISTORY|MEDICATION|ONCOLOGIC|CANCER")
TX_TERMS = (
    r"(chemotherapy|chemoimmunotherapy|immunotherapy|radiation|radiotherapy|surgery|colectomy|mastectomy|"
    r"lumpectomy|resection|hormone therapy|targeted therapy|cycles?|treatment|therapy)"
)
TX_VERB = r"(completed|underwent|received|receiving|undergone|status post|s/p|prior|previous|started|administered)"
TX_NONE = re.compile(
    r"\b(not yet (?:been )?started|has not (?:yet )?(?:been )?started|have not (?:yet )?started|"
    r"no (?:prior |previous )?(?:cancer[- ]directed |cancer |oncologic )?(?:treatment|therapy)|"
    r"treatment[- ]na[iï]ve|has not received (?:any )?(?:cancer )?(?:treatment|therapy))\b",
    re.I,
)
TX_RECEIVED = re.compile(rf"\b{TX_VERB}\b[^.]*\b{TX_TERMS}\b|\b{TX_TERMS}\b[^.]*\b{TX_VERB}\b", re.I)
TX_UNAVAILABLE = re.compile(
    r"\b(details?|dates?|regimen)\b[^.]*\b(unavailable|not available|unknown|not documented)\b", re.I
)
TX_REQUESTED = re.compile(r"\boutside (?:treatment )?records\b[^.]*\b(requested|pending)\b", re.I)
TX_TERM_RE = re.compile(rf"\b{TX_TERMS}\b", re.I)


def _treatment_received(clause: str, section: str) -> bool:
    """A treatment the patient actually had: not negated, planned, hypothetical or a relative's."""
    if not TX_RECEIVED.search(clause):
        return False
    return any(assess(clause, m.start(), m.end(), section=section).is_patient_fact for m in TX_TERM_RE.finditer(clause))


def extract_treatment(chunk: Chunk) -> Iterator[Finding]:
    if not TX_SECTION.search(chunk.section) or re.search(r"FAMILY", chunk.section):
        return
    for s in sentences(chunk.text):
        if TX_UNAVAILABLE.search(s):
            yield Finding("treatment_history", "unavailable", s, _key(s), None, s, chunk)
            continue
        if TX_REQUESTED.search(s) and not COMPLETED_RE.search(s):
            yield Finding("treatment_history", "pending", s, _key(s), None, s, chunk)
            continue
        none = TX_NONE.search(s)
        if none and assess(s, none.start(), none.end(), section=chunk.section).subject == "patient":
            yield Finding("treatment_history", "value", s, _key(s), "none", s, chunk)
        elif any(_treatment_received(c, chunk.section) for c in clauses(s)):
            yield Finding("treatment_history", "value", s, _key(s), "received", s, chunk)
        # A negated specific treatment ("has not received chemotherapy") says nothing about other
        # treatment, so it is neither "received" nor "no treatment".


# ---------------------------------------------------------------- biomarkers
MARKERS = r"ER|PR|HER2|EGFR|ALK|ROS1|PD-L1|KRAS|NRAS|BRAF|MSI|MMR|BRCA1|BRCA2|Ki-67|CD20|PIK3CA"
MARKER_LINE = re.compile(rf"^(?:-\s*)?({MARKERS})(?:\s+(?:status|result))?\s*[:=]\s*(.+)$")
MARKER_NAME_RE = re.compile(rf"(?<![A-Za-z0-9])({MARKERS})(?![A-Za-z0-9])")
BIOMARKER_CONTEXT = re.compile(rf"\b(biomarkers?|molecular|genomic|genetic|mutations?|panel|sequencing|{MARKERS})\b", re.I)
BIOMARKER_SECTION = re.compile(r"BIOMARKER|MOLECULAR|GENOMIC|IMMUNOHISTOCHEMISTRY")


def _markers_in(text: str) -> frozenset[str]:
    return frozenset(m.group(1) for m in MARKER_NAME_RE.finditer(text))


def extract_biomarkers(chunk: Chunk) -> Iterator[Finding]:
    in_section = bool(BIOMARKER_SECTION.search(chunk.section))
    if re.search(r"FAMILY", chunk.section):
        return
    for line in chunk.text.split("\n"):
        line = line.strip()
        m = MARKER_LINE.match(line)
        if m:
            marker, result = m.group(1), m.group(2).strip()
            if is_pending(result):
                yield Finding("biomarkers", "pending", line, _key(line), None, line, chunk, frozenset({marker}))
            elif UNAVAILABLE_RE.search(result) and not re.search(r"\b(positive|negative|detected|stable|high|low|equivocal)\b", result, re.I):
                yield Finding("biomarkers", "unavailable", line, _key(line), None, line, chunk, frozenset({marker}))
            else:
                yield Finding("biomarkers", "value", f"{marker}: {result}", f"{marker}={_key(result)}", marker, line, chunk)
            continue
        for s in sentences(line):
            if (in_section or BIOMARKER_CONTEXT.search(s)) and is_pending(s):
                # "Results pending." after a line listing the panel refers to the markers named there.
                subjects = _markers_in(s) or _markers_in(line) or _markers_in(chunk.text)
                yield Finding("biomarkers", "pending", s, _key(s), None, s, chunk, subjects)


# ---------------------------------------------------------------- goals
GOAL_SECTION = re.compile(r"GOAL")
GOAL_SENTENCE = re.compile(
    r"\b(patient|I)\b[^.]{0,40}\b(wants?|would like|hopes?|wishes?)\s+to\b|\bmy goal\b|\bgoals? (?:is|are)\b", re.I
)


def extract_goals(chunk: Chunk) -> Iterator[Finding]:
    in_section = bool(GOAL_SECTION.search(chunk.section))
    for s in sentences(chunk.text):
        if in_section or GOAL_SENTENCE.search(s):
            yield Finding("patient_goals", "value", s, _key(s), None, s, chunk)


# ---------------------------------------------------------------- pending documentation
def extract_pending_documents(chunk: Chunk) -> Iterator[Finding]:
    for s in sentences(chunk.text):
        if is_pending(s):
            yield Finding("pending_documentation", "pending", s, _key(s), None, s, chunk)


EXTRACTORS = {
    "diagnosis": extract_diagnosis,
    "stage": extract_stage,
    "treatment_history": extract_treatment,
    "biomarkers": extract_biomarkers,
    "patient_goals": extract_goals,
    "pending_documentation": extract_pending_documents,
}
