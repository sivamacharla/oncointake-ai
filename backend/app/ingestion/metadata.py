"""Read document metadata: declared header block first, then conservative fallbacks."""
from __future__ import annotations

import re
from datetime import date
from pathlib import PurePath

from ..errors import IngestionError
from ..models import DOCUMENT_TYPES

HEADER_RE = re.compile(r"^(PATIENT ID|DOCUMENT TYPE|DATE|TITLE|FACILITY)\s*:\s*(.+)$", re.I)
HEADER_KEYS = {
    "PATIENT ID": "patient_id",
    "DOCUMENT TYPE": "document_type",
    "DATE": "date",
    "TITLE": "title",
    "FACILITY": "facility",
}
ISO_DATE = re.compile(r"\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b")
US_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

TYPE_KEYWORDS: list[tuple[str, str]] = [
    ("biomarker_report", r"biomarker report|molecular pathology|genomic|next-generation sequencing"),
    ("pathology_report", r"pathology report|final diagnosis|surgical pathology"),
    ("laboratory_report", r"laboratory report|complete blood count|lab report"),
    ("oncology_consultation", r"oncology consultation|consultation note"),
    ("treatment_history", r"treatment summary|treatment history"),
    ("medication_reconciliation", r"medication reconciliation|medication list"),
    ("intake_form", r"intake questionnaire|intake form"),
    ("referral_note", r"referral"),
    ("patient_message", r"patient portal|portal message"),
]


def split_header(text: str) -> tuple[dict[str, str], str]:
    """Consume a leading 'KEY: value' header block (optionally ended by '---')."""
    meta: dict[str, str] = {}
    lines = text.split("\n")
    i = 0
    while i < len(lines) and i < 25:
        line = lines[i].strip()
        if line == "---":
            i += 1
            break
        match = HEADER_RE.match(line)
        if match:
            key, value = HEADER_KEYS[match.group(1).upper()], match.group(2).strip()
            if key in meta and meta[key] != value:
                # Two different patient IDs (or dates, types) in one header: refuse rather than pick one.
                raise IngestionError(
                    422,
                    "conflicting_metadata",
                    f"The document header gives two different values for {match.group(1).upper()} "
                    f"('{meta[key]}' and '{value}'). It was not ingested.",
                    {"field": key, "values": [meta[key], value]},
                )
            meta[key] = value
        elif line:
            break
        i += 1
    if not meta:
        return {}, text
    return meta, "\n".join(lines[i:]).strip()


IDENTITY_LINE = re.compile(r"^\s*PATIENT ID\s*:\s*(\S+)\s*$", re.I | re.M)


def identity_lines(text: str) -> set[str]:
    """Patient IDs stated anywhere in the body (later pages of a PDF, appended notes)."""
    return {m.group(1).strip() for m in IDENTITY_LINE.finditer(text)}


def parse_date(value: str | None) -> str | None:
    if not value:
        return None
    m = ISO_DATE.search(value)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            return None
    m = US_DATE.search(value)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(1)), int(m.group(2))).isoformat()
        except ValueError:
            return None
    return None


def classify_document_type(declared: str | None, text: str, filename: str) -> str:
    if declared:
        normalized = re.sub(r"[\s-]+", "_", declared.strip().lower())
        if normalized in DOCUMENT_TYPES:
            return normalized
    haystack = f"{PurePath(filename).stem.replace('_', ' ')}\n{text[:2000]}".lower()
    for doc_type, pattern in TYPE_KEYWORDS:
        if re.search(pattern, haystack):
            return doc_type
    return "other"


def default_title(document_type: str, filename: str) -> str:
    if document_type != "other":
        return document_type.replace("_", " ").title()
    return PurePath(filename).stem.replace("_", " ").title()
