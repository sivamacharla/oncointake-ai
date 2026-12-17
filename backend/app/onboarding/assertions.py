"""Clinical assertion classification for a mention inside one sentence.

A small rule set in the spirit of NegEx / ConText (Chapman et al.). For a target span (for
example "Stage IV" or "breast cancer") it decides:

  status   affirmed | negated | uncertain | hypothetical | retracted
  subject  patient | family | other

Cues have a direction and a scope. A pre-cue ("no evidence of", "possible", "if") applies to
targets that follow it within the same clause and a few words; a post-cue ("was ruled out",
"is suspected", "remains a possibility", "not confirmed") applies to targets just before it.
A retracted finding was withdrawn or marked as an error ("Stage IV was entered in error",
"EGFR: positive (entered in error)", "erroneously reported as stage IV"); like the other
non-affirmed statuses it never becomes a documented value.
The subject is found the same way in both directions: "mother diagnosed with breast cancer" and
"breast cancer diagnosed in mother" / "EGFR: positive (mother only)" are both family findings. Clauses end at ';' and at
contrast words ("but", "however", "although", ...). Hypothetical scope also ends at a comma, so
"If stage III is confirmed, staging will be reviewed" affects only the conditional clause.

The rules are deliberately conservative for extraction: anything not clearly affirmed for the
patient is dropped, and the field falls back to a follow-up question. They are not a clinical
NLP system and were checked only against the synthetic records and edge cases in this repo.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Status = Literal["affirmed", "negated", "uncertain", "hypothetical", "retracted"]
Subject = Literal["patient", "family", "other"]

PRE_WINDOW = 8  # words between a pre-cue and the target
POST_WINDOW = 6  # words between the target and a post-cue

_TERMINATOR = re.compile(
    r";|\b(?:but|however|although|though|except|whereas|aside from|apart from|other than)\b", re.I
)
_COMMA = re.compile(r",")

# Phrases that contain a negation word but do not negate ("not otherwise specified").
_PSEUDO = re.compile(
    r"\b(?:not otherwise specified|not only|no change|no increase|no decrease|not necessarily|"
    r"no further|not limited to|without delay|gram[- ]negative|no longer pending)\b",
    re.I,
)

# Uncertainty is checked before negation because several uncertainty cues contain negation words.
_UNCERTAIN_PRE = re.compile(
    r"\b(?:possible|possibly|probable|probably|likely|suspected|suspect|suspicious for|suspicion (?:of|for)|"
    r"concern(?:ing)? for|questionable|query|r/o|rule out|cannot (?:be )?(?:excluded?|ruled? out)|"
    r"may (?:represent|be|have)|might (?:represent|be|have)|could (?:represent|be)|presumed|presumptive|"
    r"provisional|working diagnosis|differential(?: diagnosis)?(?: includes?)?|suggestive of|worrisome for|"
    r"indeterminate for|equivocal for|favou?r(?:ing|s|ed)?|versus|vs\.?)\b",
    re.I,
)
_DOUBT_WORDS = (
    r"suspected|possible|probable|likely|questionable|questioned|uncertain|unclear|undetermined|indeterminate|"
    r"equivocal|presumed|presumptive|provisional|favou?red|considered|in question|under consideration|"
    r"being considered|not (?:yet )?(?:been )?(?:confirmed|established)"
)
_UNCERTAIN_POST = re.compile(
    rf"\b(?:(?:is|was|are|were|remains?|remained|seems?|appears?)(?: to be)? (?:{_DOUBT_WORDS})|"
    r"(?:is|was|are|were|remains?|remained|represents?) (?:still )?(?:a |an )?(?:possibility|consideration|concern|"
    r"differential(?: diagnosis)?|question|working diagnosis)|"
    r"(?:is|was|are|were|remains?) (?:still )?(?:on|in) the differential|"
    r"(?:has|have) not (?:yet )?been confirmed|not (?:yet )?confirmed|unconfirmed|yet to be confirmed|"
    r"to be (?:confirmed|determined)|pending confirmation|awaiting confirmation|cannot be (?:excluded|ruled out)|"
    r"(?:is|was|are|were) not (?:excluded|ruled out)|not excluded|not ruled out)\b|\?",
    re.I,
)
# A doubt word directly after the finding: "Stage IV possible.", "Stage III (suspected)", "stage II vs III".
_UNCERTAIN_NEXT = re.compile(
    r"\s*[,(\-:]?\s*(?:(?:possible|probable|likely|suspected|questionable|presumed|presumptive|provisional)"
    r"\s*(?:[.;:)\]?]|$)|(?:versus|vs\.?)\s)",
    re.I,
)
_NEGATION_PRE = re.compile(
    r"\b(?:no evidence of|no signs? of|no sign of|no|not|without|negative for|free of|absence of|absent|denies|"
    r"denied|never|ruled out|rules out|excludes?|excluded|(?:has|have|had|did|does|do|is|was|were|are) not|"
    r"(?:has|have|had|did|does|is|was|were|are)n't|nor)\b",
    re.I,
)
_NEGATION_POST = re.compile(
    r"\b(?:(?:is|was|are|were|has been|have been|had been) (?:ruled out|excluded|absent|not (?:seen|present|identified|found|detected))|"
    r"ruled out|excluded|not (?:seen|present|identified|found|detected)|is absent|are absent|unlikely)\b",
    re.I,
)
_HYPOTHETICAL_PRE = re.compile(
    r"\b(?:if|unless|whether|in case|in the event(?: that)?|should|once|assuming|provided that|would|"
    r"will(?: be)?|plans? to|planned|planning|scheduled|to be scheduled|is to (?:start|begin|receive)|"
    r"candidate for|eligible for|consider(?:ing|ed)?|discuss(?:ed|ing)?|offered|recommended|"
    r"to (?:start|begin|undergo|receive))\b",
    re.I,
)
# Withdrawn or erroneous findings. Checked before uncertainty and negation: "Stage IV was ruled out
# in error" is a retraction, not a negation. "Corrected" counts only for the value that was corrected
# ("Stage IV was corrected to stage III"), never for the corrected value itself.
_ERROR_PHRASE = (
    r"(?:entered|documented|charted|recorded|reported|listed|transcribed|dictated|filed|coded|attributed)\s+"
    r"(?:in error|erroneously|incorrectly|by mistake|on the wrong (?:patient|chart|record))|"
    r"in error|erroneous(?:ly)?|(?:a |an )?(?:documentation|transcription|charting|clerical|data entry) error"
)
_WITHDRAWN = (
    r"retracted|withdrawn|rescinded|revoked|voided|invalid(?:ated)?|nullified|struck|superseded|incorrect|wrong|"
    r"erroneous|not valid|no longer valid|(?:to be )?disregarded"
)
# "was corrected" / "was amended" retract the value before them; "(corrected report)" may label the new one.
_REVISED = r"corrected|amended|revised"
_RETRACTED_POST = re.compile(
    rf"\b(?:(?:is|was|are|were|has been|have been|had been|has since been|being)\s+(?:{_WITHDRAWN}|{_REVISED}|{_ERROR_PHRASE})|"
    rf"{_ERROR_PHRASE}|no longer valid|please disregard|disregard)\b|"
    rf"\(\s*(?:{_WITHDRAWN}|{_ERROR_PHRASE}|see (?:correction|addendum|amended report))\b",
    re.I,
)
_RETRACTED_PRE = re.compile(
    r"\b(?:erroneous(?:ly)?|incorrect(?:ly)?|mistaken(?:ly)?|invalid(?:ated)?|retracted|rescinded|voided|"
    r"in error:?|(?:previously|originally|initially) (?:reported|documented|listed|recorded|charted|stated|entered)"
    r"(?: as)?)\b",
    re.I,
)
# Doubt inside a reported value ("EGFR: possibly positive", "KRAS: G12C?").
_UNCERTAIN_VALUE = re.compile(
    r"\b(?:possible|possibly|probable|probably|likely|suspected|suspicious|questionable|presumed|presumptive|"
    r"provisional|tentative(?:ly)?|preliminary|unconfirmed|not (?:yet )?confirmed|to be confirmed|pending confirmation|"
    r"cannot (?:be )?(?:excluded?|ruled? out)|may (?:be|represent)|might (?:be|represent)|could (?:be|represent)|"
    r"suggestive of|favou?rs?|r/o|rule out|versus|vs\.?)(?![A-Za-z0-9])|\?",
    re.I,
)
# Conditional cues whose scope ends at a comma ("If stage III is confirmed, ...").
_CONDITIONAL = re.compile(r"\b(?:if|unless|whether|in case|in the event(?: that)?|should|once|assuming|provided that)\b", re.I)

_RELATIVE = (
    r"(?:mother|father|mom|dad|parents?|sister|brother|siblings?|aunt|uncle|grand(?:mother|father|parents?)|"
    r"cousins?|daughters?|sons?|nieces?|nephews?|relatives?|family members?)"
)
_FAMILY = re.compile(
    rf"\b(?:family history|family hx|fhx|fh:|maternal|paternal|{_RELATIVE})\b",
    re.I,
)
# A relative named after the finding as the person it belongs to: "diagnosed in (her) mother",
# "in a maternal aunt", "of his father", "(mother)", "(sister only)", "mother only".
_FAMILY_POST = re.compile(
    r"\b(?:in|of|for|affecting|among)\s+(?:(?:his|her|their|the|a|an|one|patient'?s|pt'?s)\s+)?"
    rf"(?:(?:maternal|paternal)\s+)?{_RELATIVE}\b|"
    rf"\(\s*(?:(?:his|her|their|the)\s+)?(?:(?:maternal|paternal)\s+)?(?:{_RELATIVE}|family history|fhx)\b|"
    rf"\b{_RELATIVE}\s+only\b",
    re.I,
)
_OTHER_PERSON = re.compile(r"\b(?:spouse|husband|wife|partner|donor|caregiver|friend|roommate)\b", re.I)
_FAMILY_SECTION = re.compile(r"FAMILY", re.I)


@dataclass(frozen=True)
class Assertion:
    status: Status
    subject: Subject
    cue: str | None = None

    @property
    def is_patient_fact(self) -> bool:
        return self.status == "affirmed" and self.subject == "patient"


def _clause_bounds(sentence: str, start: int, end: int, *, stop_at_comma: bool = False) -> tuple[int, int]:
    pattern = _COMMA if stop_at_comma else _TERMINATOR
    left = 0
    for m in pattern.finditer(sentence, 0, start):
        left = m.end()
    if stop_at_comma:  # a conditional clause still ends at the normal terminators too
        for m in _TERMINATOR.finditer(sentence, 0, start):
            left = max(left, m.end())
    right = len(sentence)
    m = pattern.search(sentence, end)
    if m:
        right = m.start()
    if stop_at_comma:
        t = _TERMINATOR.search(sentence, end)
        if t:
            right = min(right, t.start())
    return left, right


def _words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def _masked(text: str) -> str:
    """Blank out pseudo-negations so their words cannot act as cues (keeps offsets)."""
    return _PSEUDO.sub(lambda m: " " * len(m.group(0)), text)


def _last_pre_cue(pattern: re.Pattern[str], before: str) -> re.Match[str] | None:
    last = None
    for m in pattern.finditer(_masked(before)):
        last = m
    if last is None or _words(before[last.end() :]) > PRE_WINDOW:
        return None
    return last


def _first_post_cue(pattern: re.Pattern[str], after: str) -> re.Match[str] | None:
    m = pattern.search(_masked(after))
    if m is None or _words(after[: m.start()]) > POST_WINDOW:
        return None
    return m


def assess(sentence: str, start: int, end: int, *, section: str = "") -> Assertion:
    """Classify the mention sentence[start:end]."""
    left, right = _clause_bounds(sentence, start, end)
    before, after = sentence[left:start], sentence[end:right]

    subject: Subject = "patient"
    if (
        _FAMILY_SECTION.search(section)
        or _FAMILY.search(before)
        or re.match(r"\s*family history\b", sentence, re.I)
        or _first_post_cue(_FAMILY_POST, after)
    ):
        subject = "family"
    elif _OTHER_PERSON.search(before):
        subject = "other"

    cleft, cright = _clause_bounds(sentence, start, end, stop_at_comma=True)
    cond_before = sentence[cleft:start]
    m = _last_pre_cue(_CONDITIONAL, cond_before)
    if m:
        return Assertion("hypothetical", subject, m.group(0))
    m = _first_post_cue(_RETRACTED_POST, after) or _last_pre_cue(_RETRACTED_PRE, before)
    if m:
        return Assertion("retracted", subject, m.group(0).strip(" ("))
    m = _last_pre_cue(_UNCERTAIN_PRE, before) or _first_post_cue(_UNCERTAIN_POST, after) or _UNCERTAIN_NEXT.match(after)
    if m:
        return Assertion("uncertain", subject, m.group(0).strip())
    m = _first_post_cue(_NEGATION_POST, after) or _last_pre_cue(_NEGATION_PRE, before)
    if m:
        return Assertion("negated", subject, m.group(0))
    m = _last_pre_cue(_HYPOTHETICAL_PRE, before)
    if m:
        return Assertion("hypothetical", subject, m.group(0))
    return Assertion("affirmed", subject)


def assess_value(value: str) -> Assertion:
    """Status of a reported value, e.g. the text after "EGFR:".

    Negation is not checked here: "negative" and "not detected" are results, not denials. A value
    that is withdrawn ("positive (entered in error)"), doubtful ("possibly positive", "positive?")
    or conditional ("positive if confirmed") is not an affirmed result.
    """
    text = _masked(value)
    m = _RETRACTED_POST.search(text) or _RETRACTED_PRE.search(text)
    if m:
        return Assertion("retracted", "patient", m.group(0).strip(" ("))
    m = _UNCERTAIN_VALUE.search(text)
    if m:
        return Assertion("uncertain", "patient", m.group(0).strip())
    m = _CONDITIONAL.search(text)
    if m:
        return Assertion("hypothetical", "patient", m.group(0))
    return Assertion("affirmed", "patient")


def assess_sentence_uncertainty(sentence: str, topic: re.Pattern[str]) -> str | None:
    """Sentence-wide doubt about a topic, e.g. 'Lung cancer; diagnosis not confirmed.'"""
    for m in topic.finditer(sentence):
        tail = sentence[m.end() : m.end() + 60]
        cue = re.match(
            r"\s*(?:is |was |has |have )?(?:not (?:yet )?(?:been )?confirmed|unconfirmed|uncertain|provisional|"
            r"pending|under (?:review|investigation)|to be (?:confirmed|determined))",
            tail,
            re.I,
        )
        if cue:
            return cue.group(0).strip()
    return None
