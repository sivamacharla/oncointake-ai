"""Turn uploaded bytes (PDF, TXT, JSON) into page texts plus any structured metadata."""
from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

from ..errors import IngestionError

SUPPORTED_EXTENSIONS = {".pdf": "pdf", ".txt": "txt", ".json": "json"}
JSON_META_KEYS = ("patient_id", "document_type", "date", "title", "facility")

logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass
class ExtractedDocument:
    format: str
    pages: list[str]  # one entry per PDF page; a single entry for TXT/JSON
    meta: dict[str, str] = field(default_factory=dict)  # metadata declared inside JSON records

    @property
    def page_numbers_known(self) -> bool:
        return self.format == "pdf"


def detect_format(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            415,
            "unsupported_type",
            f"Unsupported file type '{ext or '(none)'}'. Supported: PDF, TXT, JSON.",
            {"filename": filename},
        )
    return SUPPORTED_EXTENSIONS[ext]


def check_size(size: int, max_bytes: int) -> None:
    if size == 0:
        raise IngestionError(400, "empty_document", "The file is empty.")
    if size > max_bytes:
        raise IngestionError(
            413, "document_too_large", f"File is {size} bytes; the limit is {max_bytes} bytes.", {"limit": max_bytes}
        )


def extract_document(filename: str, data: bytes, *, max_bytes: int, max_pages: int, max_chars: int) -> ExtractedDocument:
    fmt = detect_format(filename)
    check_size(len(data), max_bytes)
    if fmt == "pdf":
        doc = _extract_pdf(data, max_pages, max_chars)
    elif fmt == "json":
        doc = _extract_json(data)
    else:
        doc = ExtractedDocument("txt", [_decode_text(data)])

    total = sum(len(p) for p in doc.pages)
    if total > max_chars:
        raise _too_large(total, max_chars)
    if not any(p.strip() for p in doc.pages):
        hint = " It may be a scanned image; OCR is not supported." if fmt == "pdf" else ""
        raise IngestionError(400, "empty_document", "No text could be extracted from the document." + hint)
    return doc


def _decode_text(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError(422, "corrupted_document", "Text file is not valid UTF-8.") from exc
    if "\x00" in text:
        raise IngestionError(422, "corrupted_document", "Text file contains binary data.")
    return text


def _too_large(total: int, max_chars: int) -> IngestionError:
    return IngestionError(
        413, "document_too_large", f"Extracted text has {total} characters; the limit is {max_chars}.", {"limit": max_chars}
    )


def _extract_pdf(data: bytes, max_pages: int, max_chars: int | None = None) -> ExtractedDocument:
    if not data.lstrip()[:5] == b"%PDF-":
        raise IngestionError(422, "corrupted_document", "File does not have a PDF header.")
    from pypdf import PdfReader  # imported lazily: keeps startup fast

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # pragma: no cover - depends on the file
                raise IngestionError(422, "unsupported_document", "Encrypted PDFs are not supported.") from exc
        page_count = len(reader.pages)
        if page_count == 0:
            raise IngestionError(422, "corrupted_document", "PDF has no readable pages.")
        if page_count > max_pages:
            raise IngestionError(413, "document_too_large", f"PDF has {page_count} pages; the limit is {max_pages}.")
        pages: list[str] = []
        total = 0
        for page in reader.pages:  # stop as soon as the text limit is passed instead of extracting every page
            text = page.extract_text() or ""
            pages.append(text)
            total += len(text)
            if max_chars is not None and total > max_chars:
                raise _too_large(total, max_chars)
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(422, "corrupted_document", f"PDF could not be parsed ({type(exc).__name__}).") from exc
    return ExtractedDocument("pdf", pages)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """json.loads keeps the LAST of two equal keys, silently. For a medical record that is ambiguous
    (two patient IDs, two dates), so a repeated key rejects the whole document."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            code = "conflicting_metadata" if key in JSON_META_KEYS else "ambiguous_document"
            raise IngestionError(
                422, code, f"The JSON record repeats the key '{key}', so its content is ambiguous. It was not ingested.", {"key": key}
            )
        out[key] = value
    return out


def _all_values(obj: Any, key: str) -> list[str]:
    """Every value stored under `key`, at any depth."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and v not in (None, ""):
                found.append(str(v).strip())
            found += _all_values(v, key)
    elif isinstance(obj, list):
        for item in obj:
            found += _all_values(item, key)
    return found


def _extract_json(data: bytes) -> ExtractedDocument:
    try:
        obj = json.loads(_decode_text(data), object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise IngestionError(422, "corrupted_document", f"Invalid JSON: {exc.msg} (line {exc.lineno}).") from exc
    if not isinstance(obj, dict):
        raise IngestionError(422, "corrupted_document", "A JSON record must be an object.")
    ids = sorted(set(_all_values(obj, "patient_id")))
    if len(ids) > 1:
        raise IngestionError(
            422, "conflicting_metadata", f"The record names more than one patient ID ({', '.join(ids)}). It was not ingested.",
            {"patient_ids": ids},
        )
    meta = {k: str(obj[k]).strip() for k in JSON_META_KEYS if obj.get(k) not in (None, "")}
    sections = obj.get("sections")
    if not isinstance(sections, dict):
        sections = {k: v for k, v in obj.items() if k not in JSON_META_KEYS}
    lines: list[str] = []
    for name, content in sections.items():
        lines.append(f"{str(name).upper()}:")
        lines.extend(_render_json(content))
        lines.append("")
    return ExtractedDocument("json", ["\n".join(lines)], meta)


def _render_json(content: Any) -> list[str]:
    if isinstance(content, dict):
        out = []
        for key, value in content.items():
            if isinstance(value, (dict, list)):
                out.append(f"{key}: " + "; ".join(_render_json(value)))
            else:
                out.append(f"{key}: {value}")
        return out
    if isinstance(content, list):
        out = []
        for item in content:
            if isinstance(item, dict):
                out.append("; ".join(f"{k}: {v}" for k, v in item.items()))
            else:
                out.append(f"- {item}")
        return out
    return [str(content)]
