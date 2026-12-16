"""API integration tests through FastAPI's TestClient (offline models, mocked LLM)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.llm.providers import LLMError
from app.main import create_app
from tests.conftest import FakeReranker, make_settings, offline_embedder, read_upload


def assert_error(response, status: int, code: str):
    assert response.status_code == status, response.text
    body = response.json()["error"]
    assert body["code"] == code and body["message"] and body["request_id"]
    return body


def upload(client, patient_id: str, name: str, data: bytes, content_type: str = "text/plain"):
    return client.post(f"/api/patients/{patient_id}/documents", files={"file": (name, data, content_type)})


# ------------------------------------------------------------------ system
def test_health_reports_components(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    comps = body["components"]
    assert comps["vector_store"]["ok"] and comps["vector_store"]["mode"] == "embedded"
    assert comps["embedder"]["name"] == "hashing-384" and comps["reranker"]["available"]
    assert comps["llm"]["configured"] is False
    assert body["knowledge"]["documents"] == 24 and body["knowledge"]["flagged_chunks"] == 1


def test_request_id_is_echoed_and_security_headers_set(client):
    r = client.get("/api/health", headers={"X-Request-ID": "trace-123"})
    assert r.headers["x-request-id"] == "trace-123"
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"


def test_config_lists_strategies_and_fields(client):
    body = client.get("/api/config").json()
    assert body["strategies"] == ["bm25", "vector", "hybrid", "hybrid_rerank"]
    assert [f["name"] for f in body["fields"]][-1] == "pending_documentation"


def test_unknown_route_uses_the_error_shape(client):
    assert_error(client.get("/api/nope"), 404, "not_found")


# ------------------------------------------------------------------ patients
def test_patients_and_documents(client):
    patients = {p["patient_id"]: p for p in client.get("/api/patients").json()}
    assert len(patients) == 6 and patients["ONC-1005"]["document_count"] == 2
    docs = client.get("/api/patients/ONC-1001/documents").json()
    assert {d["format"] for d in docs} == {"pdf", "txt", "json"}
    assert_error(client.get("/api/patients/ONC-0000/documents"), 404, "patient_not_found")
    assert_error(client.get("/api/patients/bad%20id!/documents"), 422, "validation_error")


# ------------------------------------------------------------------ intake & summary
def test_intake_endpoint(client):
    body = client.get("/api/patients/ONC-1001/intake", params={"strategy": "hybrid"}).json()
    statuses = {f["field"]: f["status"] for f in body["fields"]}
    assert statuses["stage"] == "conflict" and statuses["biomarkers"] == "missing"
    assert body["strategy"] == "hybrid" and "not medical advice" in body["disclaimer"]
    assert_error(client.get("/api/patients/ONC-1001/intake", params={"strategy": "magic"}), 422, "validation_error")


def test_summary_modes(client):
    offline = client.get("/api/patients/ONC-1002/summary").json()
    assert offline["generation_mode"] == "deterministic_offline"
    llm = client.get("/api/patients/ONC-1002/summary", params={"mode": "llm"}).json()
    assert llm["generation_mode"] == "deterministic_fallback" and llm["fallback_reason"] == "llm_not_configured"


def test_llm_failure_through_the_api_falls_back(tmp_path):
    class Failing:
        name, model = "failing", "m"

        def generate_json(self, system, user):
            raise LLMError("rate_limited", "429 from mock")

    app = create_app(make_settings(tmp_path), embedder=offline_embedder(), reranker=FakeReranker(), llm_provider=Failing())
    with TestClient(app) as c:
        body = c.get("/api/patients/ONC-1001/summary", params={"mode": "llm"}).json()
    assert body["generation_mode"] == "deterministic_fallback" and body["fallback_reason"].startswith("llm_rate_limited")


def test_corrections_round_trip(client):
    r = client.put("/api/patients/ONC-1001/corrections/stage", json={"value": "Stage II", "note": "confirmed by phone"})
    stage = next(f for f in r.json()["fields"] if f["field"] == "stage")
    assert stage["status"] == "user_confirmed" and stage["record_status"] == "conflict"
    r = client.delete("/api/patients/ONC-1001/corrections/stage")
    assert next(f for f in r.json()["fields"] if f["field"] == "stage")["status"] == "conflict"
    assert_error(client.delete("/api/patients/ONC-1001/corrections/stage"), 404, "correction_not_found")
    assert_error(client.put("/api/patients/ONC-1001/corrections/prognosis", json={"value": "x"}), 422, "validation_error")
    assert_error(client.put("/api/patients/ONC-1001/corrections/stage", json={"value": "   "}), 422, "validation_error")


# ------------------------------------------------------------------ retrieval debugger
def test_retrieval_search_and_validation(client):
    body = client.post("/api/retrieval/search", json={"patient_id": "ONC-1002", "query": "biomarker panel", "strategy": "hybrid_rerank", "top_k": 3}).json()
    assert len(body["hits"]) == 3 and set(body["stage_rankings"]) == {"bm25", "vector", "rrf", "rerank"}
    assert all(h["chunk"]["patient_id"] == "ONC-1002" for h in body["hits"])
    for bad in ({"patient_id": "ONC-1002", "query": "   "}, {"patient_id": "ONC-1002", "query": "x", "top_k": 0},
                {"patient_id": "ONC-1002", "query": "x", "strategy": "nope"}, {"patient_id": "ONC-1002", "query": "x" * 501}, {}):
        assert_error(client.post("/api/retrieval/search", json=bad), 422, "validation_error")
    assert_error(client.post("/api/retrieval/search", json={"patient_id": "ONC-0000", "query": "stage"}), 404, "patient_not_found")


def test_retrieval_compare_runs_every_strategy(client):
    body = client.post("/api/retrieval/compare", json={"patient_id": "ONC-1001", "query": "cancer stage", "top_k": 3}).json()
    assert set(body["results"]) == {"bm25", "vector", "hybrid", "hybrid_rerank"}


# ------------------------------------------------------------------ uploads & jobs
def test_upload_ingests_and_updates_the_intake(client):
    r = upload(client, "ONC-1001", "ONC-1001_biomarker_report.txt", read_upload("ONC-1001_biomarker_report.txt"))
    assert r.status_code == 202
    job = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "completed" and job["progress"] == 100
    assert [s["stage"] for s in job["stages"]] == ["extracting", "chunking", "embedding", "indexing", "refreshing_intake"]
    assert job["result"]["intake_status"]["biomarkers"] == "documented"
    intake = client.get("/api/patients/ONC-1001/intake").json()
    assert next(f for f in intake["fields"] if f["field"] == "biomarkers")["status"] == "documented"


@pytest.mark.parametrize(
    ("patient", "name", "data", "code"),
    [
        ("ONC-1005", "referral_letter.txt", None, "duplicate_document"),
        ("ONC-1001", "corrupted_report.pdf", read_upload("corrupted_report.pdf"), "corrupted_document"),
        ("ONC-1002", "addendum.txt", read_upload("ONC-1001_record_for_wrong_patient.txt"), "patient_mismatch"),
        ("ONC-1001", "broken.json", b'{"sections": [', "corrupted_document"),
    ],
)
def test_bad_uploads_fail_the_job_with_a_code(client, patient, name, data, code):
    if data is None:
        from tests.conftest import PATIENTS_DIR

        data = (PATIENTS_DIR / "ONC-1005" / "referral_letter.txt").read_bytes()
    r = upload(client, patient, name, data)
    assert r.status_code == 202
    job = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "failed" and job["error"]["code"] == code


def test_upload_rejections_before_a_job_is_created(client, tmp_path):
    assert_error(upload(client, "ONC-1001", "scan.docx", b"PK\x03\x04"), 415, "unsupported_type")
    assert_error(upload(client, "ONC-1001", "empty.txt", b""), 400, "empty_document")
    assert_error(upload(client, "ONC-0000", "a.txt", b"x"), 404, "patient_not_found")
    assert_error(client.post("/api/patients/ONC-1001/documents"), 422, "validation_error")
    small = create_app(make_settings(tmp_path, max_upload_bytes=1000), embedder=offline_embedder(), reranker=FakeReranker(),
                       use_llm_from_settings=False)
    with TestClient(small) as c:
        assert_error(upload(c, "ONC-1001", "big.txt", b"a" * 1500), 413, "document_too_large")


def test_job_lookup_errors(client):
    assert_error(client.get("/api/jobs/0123456789abcdef"), 404, "job_not_found")
    assert_error(client.get("/api/jobs/not-a-job"), 422, "validation_error")


# ------------------------------------------------------------------ concurrency
def test_concurrent_requests_stay_isolated(client):
    patients = ["ONC-1001", "ONC-1002", "ONC-1003", "ONC-1004", "ONC-1005", "ONC-1006"]

    def work(i: int):
        pid = patients[i % len(patients)]
        if i % 2:
            r = client.get(f"/api/patients/{pid}/intake", params={"strategy": ["bm25", "hybrid", "hybrid_rerank"][i % 3]})
            body = r.json()
            cited = {c["doc_id"].split("/")[0] for f in body["fields"] for v in f["values"] + f["pending_items"] for c in v["citations"]}
            return r.status_code, body["patient_id"] == pid and cited <= {pid}
        r = client.post("/api/retrieval/search", json={"patient_id": pid, "query": "stage diagnosis treatment", "strategy": "hybrid_rerank", "top_k": 10})
        return r.status_code, all(h["chunk"]["patient_id"] == pid for h in r.json()["hits"])

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(work, range(48)))
    assert all(status == 200 and isolated for status, isolated in results)


def test_concurrent_duplicate_uploads_ingest_once(client):
    data = read_upload("ONC-1001_biomarker_report.txt")
    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(lambda _: upload(client, "ONC-1001", "report.txt", data), range(6)))
    jobs = [client.get(f"/api/jobs/{r.json()['job_id']}").json() for r in responses]
    assert sorted(j["status"] for j in jobs) == ["completed"] + ["failed"] * 5
    assert {j["error"]["code"] for j in jobs if j["error"]} == {"duplicate_document"}
    assert sum(d["filename"] == "report.txt" for d in client.get("/api/patients/ONC-1001/documents").json()) == 1


# ------------------------------------------------------------------ evaluation endpoints
def test_evaluation_run_and_results(client):
    assert_error(client.get("/api/evaluation/results"), 404, "no_evaluation_results")
    r = client.post("/api/evaluation/run")
    assert r.status_code == 202
    job = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "completed", job
    results = client.get("/api/evaluation/results").json()
    assert set(results["retrieval"]) == {"bm25", "vector", "hybrid", "hybrid_rerank"}
    csv_text = client.get("/api/evaluation/results/retrieval.csv").text
    assert csv_text.splitlines()[0].startswith("strategy,queries,precision_at_k")
