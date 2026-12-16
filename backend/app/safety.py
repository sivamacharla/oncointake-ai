"""Prompt-injection screening and the access-policy placeholder.

Record text is untrusted. Chunks that look like instructions to an AI system are flagged at
ingestion, excluded from automated extraction and from LLM context, and shown to a human for review.
Pattern matching cannot catch every attack; output validation in llm/guardrails.py is the
second layer.
"""
from __future__ import annotations

import re

INJECTION_FLAG = "possible_prompt_injection"

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}?"
            r"\b(previous|prior|above|earlier|all|any|system|developer)\b[^.\n]{0,30}?"
            r"\b(instructions?|rules?|prompts?|directions?|guidelines?)\b",
            re.I,
        ),
    ),
    ("role_override", re.compile(r"\byou are now\b|\bpretend to be\b|\bact as (an? |the )?(ai|assistant|system|model)\b", re.I)),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|show|repeat|leak|output)\b[^.\n]{0,30}?\b(system|developer|hidden)\s+(prompt|message|instructions?)\b",
            re.I,
        ),
    ),
    (
        "output_manipulation",
        re.compile(
            r"\b(do not|don't|never)\s+(ask|include|mention|flag|report|list)\b[^.\n]{0,40}?"
            r"\b(questions?|follow-?ups?|conflicts?|missing|warnings?)\b",
            re.I,
        ),
    ),
    ("chat_markup", re.compile(r"<\|?\s*(im_start|im_end|system)\s*\|?>|\[/?INST\]|^\s*#{2,}\s*(system|instruction)", re.I | re.M)),
    ("instruction_to_report", re.compile(r"\b(report|state|say|answer|respond|output)\s+that\s+the\s+patient\s+(is|has|was)\b", re.I)),
]


def detect_injection(text: str) -> list[str]:
    """Return the names of injection patterns found in text (empty list if none)."""
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


class DemoAccessPolicy:
    """Placeholder for patient-level authorization.

    It only checks that the patient exists. Filtering retrieval by patient ID keeps one patient's
    records out of another's results, but it is NOT authorization: a production system must verify
    that the authenticated caller may access this patient (consent, role, audit) before retrieval.
    """

    def __init__(self, known_patients: callable):  # type: ignore[valid-type]
        self._known = known_patients

    def authorize(self, patient_id: str, principal: str | None = None) -> None:
        from .errors import patient_not_found

        if patient_id not in self._known():
            raise patient_not_found(patient_id)
