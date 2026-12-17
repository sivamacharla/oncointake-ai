"""Regression tests for the third QA round (qa/round3/REMEDIATION.md).

qa/independent3/test_round3.py is run unchanged in CI. These tests use different sentences, across
every clinical field, so a fix that only matched the QA wording would fail here. Synthetic data only.
"""
from __future__ import annotations

import pytest

from app.container import build_container
from app.llm.guardrails import polarity_mismatches
from app.models import PatientInfo
from app.onboarding.assertions import assess, assess_value

from .conftest import FakeReranker, make_settings, offline_embedder


@pytest.fixture(scope="module")
def isolated():
    c = build_container(make_settings(), embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False, seed=False)
    counter = iter(range(10_000))

    def field(name: str, text: str, section: str = "ASSESSMENT"):
        pid = f"R3-{next(counter)}"
        c.kb.register_patient(PatientInfo(patient_id=pid, label="Synthetic", scenario="isolated note"))
        c.ingestion.ingest(pid, "note.txt", f"PATIENT ID: {pid}\n---\n{section}:\n{text}".encode())
        f = next(f for f in c.engine.build_intake(pid, "bm25").fields if f.field == name)
        return [v.value for v in f.values], f.status

    yield field
    c.vector_store.client.close()


# ---------------------------------------------------------------- 1. stages of other conditions
@pytest.mark.parametrize(
    "text",
    [
        "AKI stage 2 after contrast.",
        "Acute kidney injury, stage 2.",
        "Stage 2 pressure ulcer on the heel.",
        "Stage 1 hypertension.",
        "Stage 3 lymphedema of the left arm.",
        "Stage II sarcoidosis.",
        "Stage 2 diabetic nephropathy.",
        "Stage C heart failure; stage 3 kidney disease.",
        "Stage 4 emphysema.",
        "Stage II syphilis.",
    ],
)
def test_stage_of_another_condition_is_not_a_cancer_stage(isolated, text):
    assert isolated("stage", text)[0] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Stage IV disease.", ["Stage IV"]),
        ("Stage IV metastatic disease.", ["Stage IV"]),
        ("Stage IVB leukemia.", ["Stage IVB"]),
        ("Stage IV peritoneal carcinomatosis.", ["Stage IV"]),
        ("History of CKD; stage IIA.", ["Stage IIA"]),
        ("Stage 2 AKI and stage IIB breast cancer.", ["Stage IIB"]),
        ("Mediastinal lymphadenopathy, stage IIIA.", ["Stage IIIA"]),
        ("Stage 2 myelofibrosis.", ["Stage II"]),
    ],
)
def test_cancer_stages_next_to_other_conditions_are_kept(isolated, text, expected):
    assert isolated("stage", text)[0] == expected


# ---------------------------------------------------------------- 2. retracted, withdrawn, corrected, erroneous
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Erroneously reported as stage IV.", []),
        ("Stage II (retracted).", []),
        ("Stage III, entered on the wrong patient.", []),
        ("Stage IV has been withdrawn.", []),
        ("Stage IV was corrected to stage IIIA.", ["Stage IIIA"]),
        ("Previously documented as stage IV; now stage IIB.", ["Stage IIB"]),
        ("Stage IV was entered in error. Stage IIIA confirmed.", ["Stage IIIA"]),
        ("Stage IIIA; errors in the referral fax were fixed.", ["Stage IIIA"]),
    ],
)
def test_retracted_stage(isolated, text, expected):
    assert isolated("stage", text)[0] == expected


@pytest.mark.parametrize("text", ["Lung adenocarcinoma diagnosis was entered in error.", "Breast cancer (documented in error)."])
def test_retracted_diagnosis(isolated, text):
    assert isolated("diagnosis", text, "DIAGNOSIS")[0] == []


def test_retracted_treatment(isolated):
    values, status = isolated("treatment_history", "Completed four cycles of chemotherapy (entered in error).", "TREATMENT HISTORY")
    assert values == [] and status == "missing"
    assert isolated("treatment_history", "No prior treatment (documented in error).", "TREATMENT HISTORY")[0] == []
    assert isolated("treatment_history", "Completed four cycles of chemotherapy.", "TREATMENT HISTORY")[0] != []


def test_retracted_pending_item(isolated):
    assert isolated("pending_documentation", "Pathology report pending (entered in error).", "RECORDS")[1] == "none_identified"


# ---------------------------------------------------------------- 3 and 4. uncertain or invalidated biomarker results
@pytest.mark.parametrize(
    "line",
    [
        "KRAS: G12C detected?",
        "ALK: likely rearranged",
        "HER2: positive (retracted, see addendum)",
        "EGFR: negative (preliminary)",
        "BRAF: V600E suspected",
        "ROS1: positive, documented in error",
        "MSI: high versus stable",
    ],
)
def test_uncertain_or_invalidated_marker_result_is_not_documented(isolated, line):
    assert isolated("biomarkers", line, "BIOMARKERS")[0] == []


@pytest.mark.parametrize(
    "line",
    ["PD-L1: 50% (TPS)", "HER2: equivocal (IHC 2+)", "EGFR: not detected", "ER: positive (corrected report)", "KRAS: wild-type"],
)
def test_confirmed_marker_results_are_kept(isolated, line):
    assert isolated("biomarkers", line, "BIOMARKERS")[0] == [line]


def test_value_assessment_ignores_negative_results():
    assert assess_value("negative").status == "affirmed"
    assert assess_value("not detected").status == "affirmed"
    assert assess_value("possibly positive").status == "uncertain"
    assert assess_value("positive (entered in error)").status == "retracted"
    assert assess_value("positive if confirmed by FISH").status == "hypothetical"


def test_retraction_is_its_own_status():
    s = "Stage IV was ruled out in error."
    i = s.index("Stage IV")
    assert assess(s, i, i + 8).status == "retracted"


def test_guardrail_rejects_a_retracted_finding_stated_as_fact():
    assert polarity_mismatches("The patient is stage IV.", "Stage IV was entered in error.") == ["stage:IV"]
    assert polarity_mismatches("Stage IV was entered in error.", "Stage IV was entered in error.") == []
