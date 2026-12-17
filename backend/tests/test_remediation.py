"""Regression tests for the fixes made after the independent QA review (qa/REMEDIATION.md).

The QA suites in qa/independent are run unchanged in CI; these tests pin down the same fixes
from more angles, plus the behaviour around them that must not regress. Synthetic data only.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.container import build_container
from app.errors import IngestionError
from app.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from app.ingestion.metadata import split_header
from app.llm.guardrails import GuardrailContext, check_question, check_statement, marker_results
from app.main import create_app
from app.models import Chunk
from app.onboarding.assertions import assess
from app.onboarding.extract import extract_biomarkers, extract_diagnosis, extract_pending_documents, extract_stage, extract_treatment
from app.retrieval.embeddings import CachedEmbedder, HashingEmbedder
from app.retrieval.fusion import reciprocal_rank_fusion

from .conftest import FakeReranker, make_settings, offline_embedder


def chunk(text: str, section: str = "ASSESSMENT") -> Chunk:
    return Chunk(chunk_id="c1", doc_id="doc", patient_id="T-1", document_type="other", title="Synthetic note",
                 section=section, chunk_index=0, text=text)


def ctx(text: str, status: str = "documented", field: str = "biomarkers") -> GuardrailContext:
    return GuardrailContext("T-1", {"c1"}, {"c1": text}, {field: status}, text)


# ---------------------------------------------------------------- assertions (negation, uncertainty, subject)
@pytest.mark.parametrize(
    ("sentence", "term", "status", "subject"),
    [
        ("Stage IV was ruled out.", "Stage IV", "negated", "patient"),
        ("No evidence of metastatic disease.", "metastatic", "negated", "patient"),
        ("Possible lung cancer.", "lung cancer", "uncertain", "patient"),
        ("Findings are suspicious for lymphoma.", "lymphoma", "uncertain", "patient"),
        ("If Stage III is confirmed, staging will be reviewed.", "Stage III", "hypothetical", "patient"),
        ("Mother diagnosed with breast cancer.", "breast cancer", "affirmed", "family"),
        ("Biopsy confirmed adenocarcinoma.", "adenocarcinoma", "affirmed", "patient"),
    ],
)
def test_assertion_status_and_subject(sentence, term, status, subject):
    start = sentence.index(term)
    a = assess(sentence, start, start + len(term))
    assert (a.status, a.subject) == (status, subject)


def test_family_history_beside_the_patients_own_diagnosis():
    text = "Family history: mother diagnosed with breast cancer. Biopsy confirmed invasive ductal carcinoma of the left breast."
    assert [f.value for f in extract_diagnosis(chunk(text))] == ["Biopsy confirmed invasive ductal carcinoma of the left breast."]
    assert list(extract_stage(chunk("Her sister had Stage III ovarian cancer.", "FAMILY HISTORY"))) == []
    assert list(extract_pending_documents(chunk("Her mother's records are pending.", "FAMILY HISTORY"))) == []


def test_negation_only_applies_within_its_own_sentence():
    assert [f.value for f in extract_stage(chunk("Stage IV was ruled out. Final stage: Stage II."))] == ["Stage II"]
    assert list(extract_diagnosis(chunk("No evidence of lung cancer."))) == []
    assert list(extract_treatment(chunk("Patient declined radiation therapy.", "TREATMENT HISTORY"))) == []
    assert [f.kind for f in extract_treatment(chunk("Completed 4 cycles of chemotherapy in 2025.", "TREATMENT HISTORY"))] == ["value"]


def test_biomarker_lines_are_classified_per_marker():
    found = extract_biomarkers(chunk("EGFR: negative\nALK: pending\nPD-L1: not available", "BIOMARKERS"))
    assert [(f.value, f.kind, sorted(f.subjects)) for f in found] == [
        ("EGFR: negative", "value", []),
        ("ALK: pending", "pending", ["ALK"]),
        ("PD-L1: not available", "unavailable", ["PD-L1"]),
    ]


def test_pending_requires_an_open_request():
    assert list(extract_pending_documents(chunk("No outstanding records are pending."))) == []
    assert list(extract_pending_documents(chunk("The requested report has been received."))) == []
    assert len(list(extract_pending_documents(chunk("Outside pathology slides have been requested.")))) == 1


# ---------------------------------------------------------------- guardrails: evidence, relations, abstention
def test_guardrail_accepts_faithful_statements():
    assert check_statement("biomarkers", "EGFR: negative; HER2: positive.", ["c1"], ctx("EGFR: negative. HER2: positive.")) == []
    assert check_statement("stage", "Stage IV was ruled out.", ["c1"], ctx("Stage IV was ruled out.", field="stage")) == []
    assert check_statement("stage", "The consult note lists Stage II.", ["c1"], ctx("Assessment: Stage II.", field="stage")) == []
    conflict = ctx("Stage II. Stage III.", status="conflict", field="stage")
    assert check_statement("stage", "Records conflict: Stage II in one note and Stage III in another.", ["c1"], conflict) == []


def test_guardrail_rejects_claims_the_evidence_contradicts():
    swapped = check_statement("biomarkers", "EGFR: positive", ["c1"], ctx("EGFR: negative. HER2: positive."))
    assert any(r.startswith("unsupported_value_relation") for r in swapped)
    flipped = check_statement("stage", "Stage IV is confirmed.", ["c1"], ctx("Stage IV was ruled out.", field="stage"))
    assert any(r.startswith("unsupported_polarity") for r in flipped)
    family = check_statement("diagnosis", "The patient has breast cancer.", ["c1"],
                             ctx("Family history: mother diagnosed with breast cancer.", field="diagnosis"))
    assert any(r.startswith("unsupported_polarity") for r in family)
    embellished = check_statement("treatment_history", "Chemotherapy was tolerated well with no side effects.", ["c1"],
                                  ctx("Completed 4 cycles of chemotherapy.", field="treatment_history"))
    assert any(r.startswith("unsupported_content") for r in embellished)


def test_guardrail_field_relevance_and_conflict_completeness():
    wrong_field = check_statement("stage", "Documented in chart.", ["c1"], ctx("EGFR: positive.", field="stage"))
    assert any(r.startswith("invalid_citation_for_field") for r in wrong_field)
    partial = check_statement("stage", "There is a conflict. Stage II.", ["c1"], ctx("Stage II. Stage III.", status="conflict", field="stage"))
    assert any(r.startswith("conflict_values_incomplete") for r in partial)
    q = GuardrailContext("T-1", {"c1"}, {"c1": "Stage II."}, {"biomarkers": "missing"}, "Stage II.")
    assert "invalid_citation_for_field" in check_question("biomarkers", "Do you have a biomarker report you can share?", ["c1"], q)


def test_missing_field_statement_must_only_abstain():
    missing = ctx("", status="missing")
    assert check_statement("biomarkers", "No biomarker results are documented in the available records.", [], missing) == []
    assert check_statement("biomarkers", "No records found. Result is abnormal.", [], missing) != []


def test_marker_result_relations():
    assert marker_results("Tumor is positive for ER and PR; HER2-negative.") == {"ER": {"positive"}, "HER2": {"negative"}}
    assert marker_results("KRAS: mutation detected. MSI: microsatellite stable.") == {"KRAS": {"positive"}, "MSI": {"stable"}}


# ---------------------------------------------------------------- ingestion identity
def test_conflicting_header_ids_are_rejected_but_repeats_are_fine():
    with pytest.raises(IngestionError) as exc:
        split_header("PATIENT ID: TEST-B\nPATIENT ID: TEST-A\n---\nStage II")
    assert exc.value.code == "conflicting_metadata"
    header, _ = split_header("PATIENT ID: TEST-A\nPATIENT ID: TEST-A\n---\nStage II")
    assert header["patient_id"] == "TEST-A"


def test_identity_line_in_the_body_conflicting_with_the_header_is_rejected(empty_container):
    doc = b"PATIENT ID: ONC-1006\nDATE: 2026-01-05\n---\nASSESSMENT:\nStage II.\n\nPATIENT ID: ONC-1002\nAddendum text."
    with pytest.raises(IngestionError) as exc:
        empty_container.ingestion.ingest("ONC-1006", "addendum.txt", doc)
    assert exc.value.code == "conflicting_metadata"


def test_document_without_an_id_is_marked_unverified(empty_container):
    result = empty_container.ingestion.ingest("ONC-1006", "note.txt", b"ASSESSMENT:\nFollow-up visit, no new findings.")
    assert result.document.patient_id_verified is False
    assert any("unverified" in w for w in result.warnings)


# ---------------------------------------------------------------- retrieval: no-answer, fusion, caches, metrics
def test_off_topic_query_returns_no_answer(container):
    for strategy in ("bm25", "vector", "hybrid", "hybrid_rerank"):
        res = container.retrieval.retrieve("ONC-1001", "zxqvplmnb qwrtyk", strategy, 5)
        assert res.hits == [] and res.no_answer, strategy
    answer = container.retrieval.retrieve("ONC-1001", "What stage is the cancer?", "hybrid", 5)
    assert answer.hits and not answer.no_answer


def test_thresholds_can_be_turned_off(tmp_path):
    c = build_container(make_settings(tmp_path, relevance_thresholds_enabled=False), embedder=offline_embedder(),
                        reranker=FakeReranker(), use_llm_from_settings=False, seed=True)
    assert c.retrieval.retrieve("ONC-1001", "zxqvplmnb qwrtyk", "vector", 5).hits  # nearest neighbours, however poor


def test_rrf_weights():
    assert [i for i, _ in reciprocal_rank_fusion({"bm25": ["a"], "vector": ["b"]}, weights={"bm25": 1, "vector": 0})] == ["a"]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"bm25": ["a"]}, weights={"bm25": -1})
    fused = reciprocal_rank_fusion({"bm25": ["a", "a", "b"]})
    assert [i for i, _ in fused] == ["a", "b"]
    assert fused[0][1] == pytest.approx(1 / 61)  # the repeated "a" counts once, at its best rank


def test_settings_reject_two_zero_weights():
    with pytest.raises(ValueError):
        make_settings(bm25_weight=0, vector_weight=0)


def test_embedding_cache_limits():
    disabled = CachedEmbedder(HashingEmbedder(), max_size=0)
    disabled.embed(["a", "a", "b"])
    assert disabled.stats()["size"] == 0
    small = CachedEmbedder(HashingEmbedder(), max_size=2)
    small.embed(["a", "b", "c", "d"])
    assert small.stats()["size"] == 2
    with pytest.raises(ValueError):
        CachedEmbedder(HashingEmbedder(), max_size=-1)


def test_metrics_ignore_duplicate_ids_and_validate_k():
    assert ndcg_at_k(["a", "a"], {"a"}, 2) == 1.0
    assert precision_at_k(["a", "a", "b"], {"a"}, 2) == 0.5
    assert recall_at_k(["a", "a"], {"a", "b"}, 2) == 0.5
    assert reciprocal_rank(["x", "x", "a"], {"a"}) == 0.5
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)


# ---------------------------------------------------------------- persistence across a restart
def _app(tmp_path, db):
    return create_app(make_settings(tmp_path, state_db_path=db), embedder=offline_embedder(), reranker=FakeReranker(),
                      use_llm_from_settings=False)


def test_uploads_corrections_and_jobs_survive_a_restart(tmp_path):
    db = tmp_path / "state" / "onco.db"
    note = b"PATIENT ID: ONC-1006\nDATE: 2026-02-01\n---\nASSESSMENT:\nFollow-up visit. Stage II documented."
    with TestClient(_app(tmp_path, db)) as client:
        job = client.post("/api/patients/ONC-1006/documents", files={"file": ("followup.txt", note, "text/plain")}).json()
        assert client.get(f"/api/jobs/{job['job_id']}").json()["status"] == "completed"
        assert client.put("/api/patients/ONC-1006/corrections/patient_goals", json={"value": "Understand options"}).status_code == 200
        c = client.app.state.container
        stuck = c.jobs.create("ingest", "ONC-1006", "half_done.txt")
        c.jobs.stage(stuck.job_id, "embedding", 55)  # process "dies" here
        assert client.get("/api/health").json()["persistence"]["uploads"] == 1

    with TestClient(_app(tmp_path, db)) as client:
        docs = client.get("/api/patients/ONC-1006/documents").json()
        restored = [d for d in docs if d["filename"] == "followup.txt"]
        assert len(restored) == 1 and restored[0]["source"] == "restored" and restored[0]["doc_id"] == "ONC-1006/followup.txt"
        intake = client.get("/api/patients/ONC-1006/intake").json()
        goals = next(f for f in intake["fields"] if f["field"] == "patient_goals")
        assert goals["correction"]["value"] == "Understand options"
        assert client.get(f"/api/jobs/{job['job_id']}").json()["status"] == "completed"
        interrupted = client.get(f"/api/jobs/{stuck.job_id}").json()
        assert interrupted["status"] == "failed" and interrupted["error"]["code"] == "interrupted"
        client.delete("/api/patients/ONC-1006/corrections/patient_goals")

    with TestClient(_app(tmp_path, db)) as client:
        intake = client.get("/api/patients/ONC-1006/intake").json()
        assert next(f for f in intake["fields"] if f["field"] == "patient_goals")["correction"] is None


def test_without_a_state_path_nothing_is_written(tmp_path):
    with TestClient(_app(tmp_path, None)) as client:
        assert client.get("/api/health").json()["persistence"] == {"mode": "memory"}
    assert not any(tmp_path.rglob("*.db"))
