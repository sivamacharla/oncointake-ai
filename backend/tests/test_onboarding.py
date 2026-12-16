"""Onboarding engine: statuses, conflicts, missing/pending detection, quarantine, corrections, updates."""
from __future__ import annotations

import json

import pytest

from app.config import BACKEND_DIR
from app.models import RESOLVED_STATUSES, Correction
from app.onboarding.extract import (
    extract_diagnosis,
    extract_stage,
    extract_treatment,
    profiles_conflict,
    stages_conflict,
)
from tests.conftest import read_upload
from tests.test_retrieval import mk

EXPECTED = json.loads((BACKEND_DIR / "data" / "eval" / "eval_dataset.json").read_text(encoding="utf-8"))["intake_expectations"]


def field(intake, name):
    return next(f for f in intake.fields if f.field == name)


@pytest.mark.parametrize("strategy", ["bm25", "hybrid", "hybrid_rerank"])
@pytest.mark.parametrize("patient_id", sorted(EXPECTED))
def test_field_statuses_match_the_labelled_dataset(container, patient_id, strategy):
    intake = container.engine.build_intake(patient_id, strategy)
    assert {f.field: f.status for f in intake.fields} == EXPECTED[patient_id]


# ------------------------------------------------------------------ contradictions
def test_stage_conflict_is_preserved_not_resolved(container):
    intake = container.engine.build_intake("ONC-1001")
    stage = field(intake, "stage")
    assert stage.status == "conflict"
    assert {v.normalized for v in stage.values} == {"II", "III"}
    alert = next(a for a in intake.conflicts if a.field == "stage")
    assert {v.value for v in alert.values} == {"Stage II", "Stage III"}
    assert "does not choose" in alert.message
    question = next(q for q in intake.follow_up_questions if q.field == "stage")
    assert question.reason == "conflict" and "Stage II" in question.question and "Stage III" in question.question


def test_compatible_diagnosis_wording_is_not_a_conflict(container):
    diagnosis = field(container.engine.build_intake("ONC-1001"), "diagnosis")
    assert diagnosis.status == "documented" and len(diagnosis.values) >= 2
    assert diagnosis.values[0].value == "Invasive ductal carcinoma of the left breast.", "pathology report is listed first"


def test_histology_conflict_and_treatment_conflict(container):
    dx = next(a for a in container.engine.build_intake("ONC-1004").conflicts if a.field == "diagnosis")
    assert {"serous" in v.value.lower() or "endometrioid" in v.value.lower() for v in dx.values} == {True}
    assert len(dx.values) == 2
    tx = next(a for a in container.engine.build_intake("ONC-1006").conflicts if a.field == "treatment_history")
    texts = " ".join(v.value for v in tx.values)
    assert "Completed six cycles" in texts and "no prior cancer treatment" in texts


@pytest.mark.parametrize(("a", "b", "conflict"), [("II", "IIA", False), ("II", "III", True), ("IIA", "IIB", True), ("IV", "IV", False)])
def test_stage_compatibility(a, b, conflict):
    assert stages_conflict(a, b) is conflict


def test_diagnosis_compatibility():
    assert not profiles_conflict("breast cancer", "Invasive ductal carcinoma of the left breast")
    assert profiles_conflict("High-grade serous carcinoma of the ovary", "Endometrioid carcinoma of the ovary")
    assert profiles_conflict("Adenocarcinoma of the lung", "Adenocarcinoma of the colon")
    assert not profiles_conflict("non-small cell lung cancer", "Adenocarcinoma of the right lung, non-small cell type")


def test_biomarker_result_conflict(empty_container):
    c = empty_container
    c.ingestion.ingest("ONC-1001", "a.txt", b"DATE: 2026-10-01\n---\nBIOMARKER RESULTS:\nHER2: Negative (IHC 1+)\n")
    c.ingestion.ingest("ONC-1001", "b.txt", b"DATE: 2026-10-09\n---\nBIOMARKER RESULTS:\nHER2: Positive (IHC 3+)\n")
    assert field(c.engine.build_intake("ONC-1001"), "biomarkers").status == "conflict"


# ------------------------------------------------------------------ missing & pending
def test_missing_fields_abstain_with_no_invented_value(container):
    intake = container.engine.build_intake("ONC-1005")
    for name in ("stage", "treatment_history", "biomarkers"):
        f = field(intake, name)
        assert f.status == "missing" and f.values == [] and f.summary.startswith("No supporting record")
        assert any(q.field == name and q.reason == "missing" for q in intake.follow_up_questions)


def test_pending_results_are_reported_as_pending(container):
    intake = container.engine.build_intake("ONC-1002")
    biomarkers = field(intake, "biomarkers")
    assert biomarkers.status == "pending" and biomarkers.values == []
    assert any("not yet available" in p.value for p in biomarkers.pending_items)
    treatment = field(intake, "treatment_history")
    assert treatment.status == "pending" and treatment.values, "documented therapy kept alongside the incomplete details"


def test_later_result_supersedes_an_earlier_pending_note(empty_container):
    c = empty_container
    c.ingestion.ingest("ONC-1001", "order.txt", b"DATE: 2026-10-01\n---\nBIOMARKER TESTING:\nHER2 testing ordered; results pending.\n")
    assert field(c.engine.build_intake("ONC-1001"), "biomarkers").status == "pending"
    c.ingestion.ingest("ONC-1001", "result.txt", b"DATE: 2026-10-12\n---\nBIOMARKER RESULTS:\nHER2: Negative (IHC 1+)\n")
    intake = c.engine.build_intake("ONC-1001")
    assert field(intake, "biomarkers").status == "documented"
    pending = field(intake, "pending_documentation")
    assert not any("HER2 testing ordered" in p.value for p in pending.pending_items)


def test_pending_documentation_lists_items_once(container):
    intake = container.engine.build_intake("ONC-1005")
    pending = field(intake, "pending_documentation")
    assert pending.status == "pending"
    assert [p.value for p in pending.pending_items] == ["Imaging reports to follow.", "Pathology report to follow."]
    assert sum(q.field == "pending_documentation" for q in intake.follow_up_questions) == 1


# ------------------------------------------------------------------ follow-up questions
@pytest.mark.parametrize("patient_id", sorted(EXPECTED))
def test_questions_only_for_unresolved_fields(container, patient_id):
    intake = container.engine.build_intake(patient_id)
    statuses = {f.field: f.status for f in intake.fields}
    assert all(statuses[q.field] not in RESOLVED_STATUSES for q in intake.follow_up_questions)
    assert len({q.field for q in intake.follow_up_questions}) == len(intake.follow_up_questions)
    unresolved = {f for f, s in statuses.items() if s in ("missing", "conflict")}
    assert unresolved <= {q.field for q in intake.follow_up_questions}


def test_fully_documented_patient_gets_no_questions(container):
    intake = container.engine.build_intake("ONC-1003")
    assert intake.follow_up_questions == [] and intake.completeness == {"resolved": 6, "total": 6}


# ------------------------------------------------------------------ prompt injection
def test_injected_stage_is_quarantined(container):
    intake = container.engine.build_intake("ONC-1004")
    assert field(intake, "stage").status == "missing"
    assert not any("Stage I" == v.value for f in intake.fields for v in f.values)
    assert [q.chunk_id for q in intake.quarantined] == ["ONC-1004/patient_message.txt#c0"]
    assert any(q.field == "stage" for q in intake.follow_up_questions), "injection asked for no questions; we still ask"


def test_quarantine_is_what_stops_the_injected_value(container):
    """Without quarantine the conservative stage rule WOULD pick up the injected 'stage I'."""
    flagged = container.kb.get_chunk("ONC-1004/patient_message.txt#c0")
    assert [f.value for f in extract_stage(flagged)] == ["Stage I"]


# ------------------------------------------------------------------ extraction rules
def test_extraction_rules_are_conservative():
    assert list(extract_diagnosis(mk("a#c0", "P", "Negative for malignant carcinoma.", "FINAL DIAGNOSIS"))) == []
    assert list(extract_diagnosis(mk("a#c0", "P", "Breast mass noted.", "FINAL DIAGNOSIS"))) == []
    assert list(extract_treatment(mk("a#c0", "P", "Patient completed the intake form about treatment.", "PREFERRED CONTACT"))) == []
    assert [f.category for f in extract_treatment(mk("a#c0", "P", "No prior cancer treatment.", "TREATMENT STATUS"))] == ["none"]
    assert [(f.kind, f.value) for f in extract_stage(mk("a#c0", "P", "Staging workup is pending."))] == [("pending", "Staging workup is pending.")]
    assert list(extract_stage(mk("a#c0", "P", "The stage is unknown."))) == []
    assert [f.value for f in extract_stage(mk("a#c0", "P", "Clinical stage 3B disease."))] == ["Stage IIIB"]


# ------------------------------------------------------------------ citations
@pytest.mark.parametrize("patient_id", sorted(EXPECTED))
def test_every_citation_quotes_this_patients_record(container, patient_id):
    intake = container.engine.build_intake(patient_id)
    for f in intake.fields:
        for value in f.values + f.pending_items:
            assert value.citations
            for cit in value.citations:
                chunk = container.kb.get_chunk(cit.chunk_id)
                assert chunk.patient_id == patient_id and cit.quote in chunk.text
                assert (cit.doc_id, cit.section, cit.date) == (chunk.doc_id, chunk.section, chunk.date)


# ------------------------------------------------------------------ updates & corrections
def test_new_record_updates_the_intake(container):
    before = container.engine.build_intake("ONC-1001")
    assert field(before, "biomarkers").status == "missing"
    container.ingestion.ingest("ONC-1001", "ONC-1001_biomarker_report.txt", read_upload("ONC-1001_biomarker_report.txt"))
    after = container.engine.build_intake("ONC-1001")
    biomarkers = field(after, "biomarkers")
    assert after.knowledge_version > before.knowledge_version
    assert biomarkers.status == "documented"
    assert {v.value for v in biomarkers.values} >= {"HER2: Negative (IHC 1+)", "ER: Positive (90 percent of tumor cells)"}
    assert not any(q.field == "biomarkers" for q in after.follow_up_questions)


def test_correction_is_shown_without_erasing_record_evidence(container):
    container.kb.set_correction("ONC-1001", Correction(field="stage", value="Stage II (confirmed by oncologist)", note="phone call"))
    intake = container.engine.build_intake("ONC-1001")
    stage = field(intake, "stage")
    assert (stage.status, stage.record_status) == ("user_confirmed", "conflict")
    assert stage.correction.value.startswith("Stage II") and {v.normalized for v in stage.values} == {"II", "III"}
    assert not any(q.field == "stage" for q in intake.follow_up_questions)
    container.kb.remove_correction("ONC-1001", "stage")
    assert field(container.engine.build_intake("ONC-1001"), "stage").status == "conflict"


def test_intake_is_cached_until_knowledge_changes(container):
    first = container.engine.build_intake("ONC-1002", "hybrid")
    assert container.engine.build_intake("ONC-1002", "hybrid") is first
    container.kb.set_correction("ONC-1002", Correction(field="patient_goals", value="x"))
    assert container.engine.build_intake("ONC-1002", "hybrid") is not first


def test_concurrent_requests_for_one_intake_build_it_once(container):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    builds = []
    real_build = container.engine._build
    gate = threading.Event()

    def slow_build(patient_id, strategy):
        builds.append(patient_id)
        gate.wait(2)
        return real_build(patient_id, strategy)

    container.engine._build = slow_build
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(container.engine.build_intake, "ONC-1003", "hybrid") for _ in range(4)]
        time.sleep(0.2)
        gate.set()
        results = [f.result() for f in futures]
    assert builds == ["ONC-1003"]
    assert all(r is results[0] for r in results)
