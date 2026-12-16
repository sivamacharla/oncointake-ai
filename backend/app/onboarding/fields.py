"""Intake field definitions: label, retrieval queries, and the question asked when a field is missing."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    queries: tuple[str, ...]
    missing_question: str | None


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec(
        "diagnosis",
        "Diagnosis (as documented)",
        ("final diagnosis pathology report", "cancer diagnosis documented", "what type of cancer was found"),
        "We could not find a documented diagnosis or pathology report. Do you have a pathology report or diagnosis letter you can share?",
    ),
    FieldSpec(
        "stage",
        "Documented stage",
        ("cancer stage", "staging assessment", "clinical stage documented in the assessment"),
        "We could not find a documented cancer stage. Has your care team recorded a stage, and could you share that record?",
    ),
    FieldSpec(
        "treatment_history",
        "Treatment history",
        ("treatment history", "prior cancer treatment chemotherapy surgery radiation", "has cancer treatment started"),
        "We could not find your treatment history. Could you share a treatment summary or a recent medication list?",
    ),
    FieldSpec(
        "biomarkers",
        "Biomarker report",
        ("biomarker results", "biomarker testing molecular report", "ER PR HER2 EGFR ALK PD-L1 KRAS MSI BRCA results"),
        "We could not find a biomarker or molecular testing report. Do you have one, or do you know whether testing was ordered?",
    ),
    FieldSpec(
        "patient_goals",
        "Patient goals",
        ("patient goals", "what the patient wants to understand", "patient hopes questions for the care team"),
        "What would you most like help understanding before your next appointment?",
    ),
    FieldSpec(
        "pending_documentation",
        "Pending documentation",
        ("pending results", "records requested not yet received", "reports to follow awaiting"),
        None,
    ),
)
FIELD_BY_NAME = {spec.name: spec for spec in FIELD_SPECS}
