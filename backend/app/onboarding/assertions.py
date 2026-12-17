"""Clinical assertion classification for a mention inside one sentence.

A small rule set in the spirit of NegEx / ConText (Chapman et al.). For a target span (for
example "Stage IV" or "breast cancer") it decides:

  status   affirmed | negated | uncertain | hypothetical
  subject  patient | family | other

Cues have a direction and a scope. A pre-cue ("no evidence of", "possible", "if") applies to
targets that follow it within the same clause and a few words; a post-cue ("was ruled out",
"is suspected", "not confirmed") applies to targets just before it. Clauses end at ';' and at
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

Status = Literal["affirmed", "negated", "uncertain", "hypothetical"]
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
_UNCERTAIN_POST = re.compile(
    r"\b(?:is|was|are|were) (?:suspected|possible|probable|likely|questioned|not (?:yet )?(?:been )?confirmed)|"
    r"(?:has|have) not (?:yet )?been confirmed|not (?:yet )?confirmed|unconfirmed|yet to be confirmed|"
    r"to be confirmed|pending confirmation|awaiting confirmation|cannot be (?:excluded|ruled out)|"
    r"(?:is|was|are|were) not (?:excluded|ruled out)|not excluded|not ruled out|(?:is|was) uncertain|\?"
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
# Conditional cues whose scope ends at a comma ("If stage III is confirmed, ...").
_CONDITIONAL = re.compile(r"\b(?:if|unless|whether|in case|in the event(?: that)?|should|once|assuming|provided that)\b", re.I)

_FAMILY = re.compile(
    r"\b(?:family history|family hx|fhx|fh:|mother|father|mom|dad|sister|brother|siblings?|aunt|uncle|"
    r"grand(?:mother|father|parents?)|cousins?|daughters?|sons?|nieces?|nephews?|maternal|paternal|"
    r"relatives?|family members?)\b",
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
    if _FAMILY_SECTION.search(section) or _FAMILY.search(before) or re.match(r"\s*family history\b", sentence, re.I):
        subject = "family"
    elif _OTHER_PERSON.search(before):
        subject = "other"

    cleft, cright = _clause_bounds(sentence, start, end, stop_at_comma=True)
    cond_before = sentence[cleft:start]
    m = _last_pre_cue(_CONDITIONAL, cond_before)
    if m:
        return Assertion("hypothetical", subject, m.group(0))
    m = _last_pre_cue(_UNCERTAIN_PRE, before) or _first_post_cue(_UNCERTAIN_POST, after)
    if m:
        return Assertion("uncertain", subject, m.group(0))
    m = _first_post_cue(_NEGATION_POST, after) or _last_pre_cue(_NEGATION_PRE, before)
    if m:
        return Assertion("negated", subject, m.group(0))
    m = _last_pre_cue(_HYPOTHETICAL_PRE, before)
    if m:
        return Assertion("hypothetical", subject, m.group(0))
    return Assertion("affirmed", subject)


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
