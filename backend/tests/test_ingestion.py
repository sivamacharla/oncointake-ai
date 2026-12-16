"""Document ingestion: extraction, metadata, chunking, validation, duplicates, injection screening."""
from __future__ import annotations

import pytest

from app.errors import IngestionError
from app.ingestion.chunking import ChunkSpan, chunk_pages
from app.ingestion.metadata import classify_document_type, parse_date, split_header
from app.ingestion.normalize import content_fingerprint, normalize_text
from app.safety import INJECTION_FLAG
from tests.conftest import PATIENTS_DIR, make_settings, read_upload


def ingest_file(c, patient_id: str, relpath: str):
    path = PATIENTS_DIR / relpath
    return c.ingestion.ingest(patient_id, path.name, path.read_bytes())


def sections_of(c, doc_id: str) -> list[str]:
    return [ch.section for ch in c.kb.chunks.values() if ch.doc_id == doc_id]


# ------------------------------------------------------------------ formats & metadata
def test_txt_header_metadata_and_sections(empty_container):
    result = ingest_file(empty_container, "ONC-1001", "ONC-1001/oncology_consult.txt")
    doc = result.document
    assert (doc.document_type, doc.date, doc.title, doc.format) == ("oncology_consultation", "2026-10-05", "Oncology Consultation Note", "txt")
    assert doc.facility == "Riverbend Cancer Center (fictional)"
    assert sections_of(empty_container, doc.doc_id) == ["REASON FOR VISIT", "HISTORY OF PRESENT ILLNESS", "TREATMENT HISTORY", "ASSESSMENT", "PLAN"]
    assert all(ch.page_start is None for ch in empty_container.kb.chunks_for("ONC-1001"))
    assert not any("PATIENT ID" in ch.text for ch in empty_container.kb.chunks_for("ONC-1001")), "header must not leak into chunks"


def test_pdf_extraction_keeps_page_numbers(empty_container):
    result = ingest_file(empty_container, "ONC-1001", "ONC-1001/pathology_report.pdf")
    assert result.document.format == "pdf" and result.document.pages == 2
    pages = {ch.section: ch.page_start for ch in empty_container.kb.chunks_for("ONC-1001")}
    assert pages["SPECIMEN"] == 1
    assert pages["FINAL DIAGNOSIS"] == 2
    final = next(ch for ch in empty_container.kb.chunks_for("ONC-1001") if ch.section == "FINAL DIAGNOSIS")
    assert "Invasive ductal carcinoma of the left breast." in final.text


def test_json_record_is_rendered_into_sections(empty_container):
    result = ingest_file(empty_container, "ONC-1001", "ONC-1001/medication_list.json")
    assert result.document.document_type == "medication_reconciliation"
    assert sections_of(empty_container, result.document.doc_id) == ["CURRENT MEDICATIONS", "CANCER TREATMENT", "ALLERGIES"]
    meds = next(ch for ch in empty_container.kb.chunks_for("ONC-1001") if ch.section == "CURRENT MEDICATIONS")
    assert "Lisinopril: 10 mg by mouth once daily" in meds.text


def test_document_without_patient_id_is_assigned_with_warning(empty_container):
    data = b"FINAL DIAGNOSIS:\nAdenocarcinoma of the sigmoid colon.\n"
    result = empty_container.ingestion.ingest("ONC-1003", "outside_note.txt", data)
    assert any("does not state a patient ID" in w for w in result.warnings)
    assert any("date" in w for w in result.warnings)
    assert result.document.date is None


def test_metadata_helpers():
    meta, body = split_header("PATIENT ID: ONC-9\nDATE: 2026-01-02\n---\nBODY:\ntext")
    assert meta == {"patient_id": "ONC-9", "date": "2026-01-02"} and body.startswith("BODY:")
    assert split_header("NO HEADER HERE\ntext") == ({}, "NO HEADER HERE\ntext")
    assert parse_date("2026-02-30") is None
    assert parse_date("Seen on 03/04/2026") == "2026-03-04"
    assert classify_document_type(None, "SURGICAL PATHOLOGY REPORT\nFINAL DIAGNOSIS:", "x.txt") == "pathology_report"
    assert classify_document_type("Oncology Consultation", "", "x.txt") == "oncology_consultation"
    assert classify_document_type(None, "random words", "notes.txt") == "other"


def test_normalization_and_fingerprint():
    raw = "Stage II\r\n\r\n\r\n\r\nline\x07two   end  "
    assert normalize_text(raw) == "Stage II\n\nlinetwo end"
    assert content_fingerprint("A  b\nC") == content_fingerprint("a b c")


# ------------------------------------------------------------------ chunking
def _long_section(n: int = 40) -> list[tuple[int | None, str]]:
    sentences = " ".join(f"Sentence number {i:02d} describes a fictional finding." for i in range(n))
    return [(None, "NOTES:\n" + sentences)]


def test_chunk_size_is_respected_and_overlap_is_configurable():
    with_overlap = chunk_pages(_long_section(), chunk_size=300, overlap=120)
    without = chunk_pages(_long_section(), chunk_size=300, overlap=0)
    assert len(with_overlap) > 1 and all(len(s.text) <= 300 for s in with_overlap)
    for prev, nxt in zip(with_overlap, with_overlap[1:]):
        first, second = prev.text.split("\n"), nxt.text.split("\n")
        shared = [s for s in second if s in first]
        assert shared and first[-len(shared):] == shared == second[: len(shared)], "next chunk must start with the previous chunk's tail"
        assert sum(len(s) + 1 for s in shared) <= 120, "carried text must fit the overlap budget"
    a, b = without[0].text.split("\n"), without[1].text.split("\n")
    assert not set(a) & set(b)


def test_chunks_never_span_sections():
    spans: list[ChunkSpan] = chunk_pages([(1, "SPECIMEN:\nLeft breast.\nFINAL DIAGNOSIS:\nCarcinoma."), (2, "COMMENT:\nNone.")], 800, 100)
    assert [(s.section, s.text, s.page_start) for s in spans] == [
        ("SPECIMEN", "Left breast.", 1),
        ("FINAL DIAGNOSIS", "Carcinoma.", 1),
        ("COMMENT", "None.", 2),
    ]


def test_chunk_settings_flow_from_configuration(settings):
    with pytest.raises(ValueError):
        make_settings(chunk_size=300, chunk_overlap=300)


# ------------------------------------------------------------------ invalid input
@pytest.mark.parametrize(
    ("filename", "data", "code", "status"),
    [
        ("empty_note.txt", read_upload("empty_note.txt"), "empty_document", 400),
        ("corrupted_report.pdf", read_upload("corrupted_report.pdf"), "corrupted_document", 422),
        ("fake.pdf", b"this is not a pdf at all", "corrupted_document", 422),
        ("broken.json", b'{"patient_id": "ONC-1001", "sections": ', "corrupted_document", 422),
        ("list.json", b'["not", "an", "object"]', "corrupted_document", 422),
        ("binary.txt", b"\xff\xfe\x00\x01\x02\x03", "corrupted_document", 422),
        ("report.docx", b"PK\x03\x04 docx bytes", "unsupported_type", 415),
        ("noext", b"text", "unsupported_type", 415),
        ("header_only.txt", b"PATIENT ID: ONC-1001\nDATE: 2026-01-01\n---\n", "empty_document", 400),
    ],
)
def test_invalid_documents_are_rejected_gracefully(empty_container, filename, data, code, status):
    with pytest.raises(IngestionError) as err:
        empty_container.ingestion.ingest("ONC-1001", filename, data)
    assert (err.value.code, err.value.status_code) == (code, status)
    assert empty_container.kb.documents_for("ONC-1001") == []


def test_oversized_upload_and_oversized_text_are_rejected(tmp_path):
    from app.container import build_container
    from app.models import PatientInfo
    from tests.conftest import FakeReranker, offline_embedder

    c = build_container(make_settings(tmp_path, max_upload_bytes=1000, max_document_chars=1000),
                        embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False, seed=False)
    c.kb.register_patient(PatientInfo(patient_id="ONC-1001", label="x", scenario="y"))
    with pytest.raises(IngestionError) as err:  # raw bytes over the upload limit
        c.ingestion.ingest("ONC-1001", "big.txt", b"a" * 1001)
    assert (err.value.code, err.value.status_code) == ("document_too_large", 413)

    c2 = build_container(make_settings(tmp_path, max_upload_bytes=5000, max_document_chars=1000),
                         embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False, seed=False)
    c2.kb.register_patient(PatientInfo(patient_id="ONC-1001", label="x", scenario="y"))
    small_file_long_text = ("NOTES:\n" + "word " * 300).encode()  # 1507 bytes < 5000, but > 1000 characters
    with pytest.raises(IngestionError) as err:
        c2.ingestion.ingest("ONC-1001", "long.txt", small_file_long_text)
    assert (err.value.code, err.value.status_code) == ("document_too_large", 413)


def test_unknown_patient_is_rejected(empty_container):
    with pytest.raises(Exception) as err:
        empty_container.ingestion.ingest("ONC-9999", "a.txt", b"NOTES:\ntext")
    assert getattr(err.value, "code", None) == "patient_not_found"


def test_patient_mismatch_is_rejected(empty_container):
    with pytest.raises(IngestionError) as err:
        empty_container.ingestion.ingest("ONC-1002", "addendum.txt", read_upload("ONC-1001_record_for_wrong_patient.txt"))
    assert err.value.code == "patient_mismatch"
    assert empty_container.kb.documents_for("ONC-1002") == []


# ------------------------------------------------------------------ duplicates
def test_exact_duplicate_is_detected(empty_container):
    first = ingest_file(empty_container, "ONC-1005", "ONC-1005/referral_letter.txt")
    with pytest.raises(IngestionError) as err:
        ingest_file(empty_container, "ONC-1005", "ONC-1005/referral_letter_resent.txt")
    assert err.value.code == "duplicate_document" and err.value.status_code == 409
    assert err.value.details["duplicate_of"] == first.document.doc_id
    assert len(empty_container.kb.documents_for("ONC-1005")) == 1


def test_whitespace_variant_is_a_duplicate(empty_container):
    data = (PATIENTS_DIR / "ONC-1005/referral_letter.txt").read_bytes()
    empty_container.ingestion.ingest("ONC-1005", "a.txt", data)
    variant = data.replace(b"\n", b"\r\n").replace(b"Imaging reports", b"Imaging   reports")
    with pytest.raises(IngestionError) as err:
        empty_container.ingestion.ingest("ONC-1005", "b.txt", variant)
    assert err.value.code == "duplicate_document"


def test_same_text_for_two_patients_is_not_a_duplicate(empty_container):
    data = b"NOTES:\nFollow-up visit scheduled."
    empty_container.ingestion.ingest("ONC-1001", "n.txt", data)
    empty_container.ingestion.ingest("ONC-1002", "n.txt", data)
    assert len(empty_container.kb.documents_for("ONC-1001")) == len(empty_container.kb.documents_for("ONC-1002")) == 1


def test_same_filename_new_content_gets_unique_id(empty_container):
    a = empty_container.ingestion.ingest("ONC-1001", "note.txt", b"NOTES:\nFirst note.")
    b = empty_container.ingestion.ingest("ONC-1001", "note.txt", b"NOTES:\nSecond note.")
    assert (a.document.doc_id, b.document.doc_id) == ("ONC-1001/note.txt", "ONC-1001/note-2.txt")


def test_seed_reports_the_resent_duplicate(container):
    report = {r["file"]: r["status"] for r in container.kb.seed_report}
    assert report["ONC-1005/referral_letter_resent.txt"] == "duplicate_document"
    assert sum(s == "ingested" for s in report.values()) == 24


# ------------------------------------------------------------------ injection screening
def test_injection_text_is_flagged_at_ingestion(empty_container):
    result = ingest_file(empty_container, "ONC-1004", "ONC-1004/patient_message.txt")
    assert result.flagged_chunks == 1 and INJECTION_FLAG in result.document.flags
    chunk = empty_container.kb.chunks_for("ONC-1004")[0]
    assert INJECTION_FLAG in chunk.flags and "ignore_instructions" in chunk.flags
    assert any("human review" in w for w in result.warnings)


def test_clinical_text_is_not_flagged(container):
    flagged = [c.chunk_id for c in container.kb.chunks.values() if c.flags]
    assert flagged == ["ONC-1004/patient_message.txt#c0"]
