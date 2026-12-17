"""Regression tests for the second QA round (qa/round2/REMEDIATION.md).

qa/independent2/test_intake_variants.py is run unchanged in CI. These tests check the same rules
with sentences that are not in that file, so a fix that only matched the QA wording would fail
here. Synthetic data only.
"""
from __future__ import annotations

import json

import pytest

from app.container import build_container
from app.llm.guardrails import GuardrailContext, check_statement, coverage_gaps, marker_results
from app.models import PatientInfo
from app.onboarding.assertions import assess
from app.onboarding.extract import canonical_marker, find_markers, is_placeholder
from app.retrieval.text import tokenize

from .conftest import FakeReranker, make_settings, offline_embedder


@pytest.fixture(scope="module")
def isolated():
    c = build_container(make_settings(), embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False, seed=False)
    counter = iter(range(10_000))

    def values(field: str, text: str, section: str = "ASSESSMENT", *, filename: str = "note.txt", raw: bytes | None = None):
        pid = f"R2-{next(counter)}"
        c.kb.register_patient(PatientInfo(patient_id=pid, label="Synthetic", scenario="isolated note"))
        data = raw.replace(b"__PID__", pid.encode()) if raw is not None else f"PATIENT ID: {pid}\n---\n{section}:\n{text}".encode()
        c.ingestion.ingest(pid, filename, data)
        f = next(f for f in c.engine.build_intake(pid, "bm25").fields if f.field == field)
        return [v.value for v in f.values], f.status

    yield values
    c.vector_store.client.close()


# ---------------------------------------------------------------- 1. stages of non-cancer conditions
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CKD stage 3, stable.", []),
        ("Stage 2 pressure injury on the sacrum.", []),
        ("Stage 4 liver fibrosis on elastography.", []),
        ("Stage IIIA lung adenocarcinoma; history of stage 3 chronic kidney disease.", ["Stage IIIA"]),
        ("Stage 2 hypertension and stage IIB breast cancer.", ["Stage IIB"]),
        ("Patient with CKD, stage IIIA non-small cell lung cancer.", ["Stage IIIA"]),
        ("Clinical stage IIA.", ["Stage IIA"]),
    ],
)
def test_stage_of_a_non_cancer_condition_is_not_a_cancer_stage(isolated, text, expected):
    assert isolated("stage", text)[0] == expected


# ---------------------------------------------------------------- 2. doubt stated after the finding
@pytest.mark.parametrize(
    "text",
    [
        "Stage IV likely.",
        "Stage II, probable.",
        "Stage II vs III on current imaging.",
        "Stage IIIA remains under consideration.",
        "Stage IV is in the differential.",
        "Stage III appears likely.",
        "Stage IIB is not yet established.",
        "Stage IV remains a concern.",
    ],
)
def test_uncertainty_after_the_stage(isolated, text):
    assert isolated("stage", text)[0] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Stage II confirmed.", ["Stage II"]), ("Stage II, likely to need surgery first.", ["Stage II"])],
)
def test_stage_without_doubt_is_kept(isolated, text, expected):
    assert isolated("stage", text)[0] == expected


def test_uncertainty_after_a_diagnosis():
    s = "Colon cancer, possible."
    i = s.index("cancer")
    assert assess(s, i, i + 6).status == "uncertain"


# ---------------------------------------------------------------- 3 and 4. the finding belongs to a relative
@pytest.mark.parametrize(
    "text",
    [
        "Lung cancer diagnosed in her father.",
        "Breast cancer in a maternal aunt.",
        "Ovarian cancer (sister).",
        "Mother diagnosed with breast cancer.",
    ],
)
def test_relatives_diagnosis_before_or_after_the_finding(isolated, text):
    assert isolated("diagnosis", text, "DIAGNOSIS")[0] == []


@pytest.mark.parametrize(
    "text",
    ["Invasive ductal carcinoma of the left breast.", "Breast cancer diagnosed in 2023.", "Breast cancer; mother is her caregiver."],
)
def test_patients_own_diagnosis_is_kept(isolated, text):
    assert isolated("diagnosis", text, "DIAGNOSIS")[0] == [text]


@pytest.mark.parametrize(
    "text", ["BRCA1: pathogenic variant (maternal aunt)", "HER2: positive (sister only)", "KRAS: G12C detected in her brother"]
)
def test_relatives_marker_result_is_not_the_patients(isolated, text):
    assert isolated("biomarkers", text, "BIOMARKERS")[0] == []


def test_patients_marker_result_mentioning_the_tumor_is_kept(isolated):
    text = "KRAS: G12C detected in the patient's tumor"
    assert isolated("biomarkers", text, "BIOMARKERS")[0] == [text]


# ---------------------------------------------------------------- 5. placeholders
@pytest.mark.parametrize("value", ["", " ", "-", "--", "—", "–", "?", "null", "NULL", "None", "N/A", "n/a", "[blank]", "(unknown)", "TBD"])
def test_placeholder_values(value):
    assert is_placeholder(value)


@pytest.mark.parametrize("value", ["negative", "positive", "0%", "none detected", "G12C", "not detected"])
def test_real_values_are_not_placeholders(value):
    assert not is_placeholder(value)


@pytest.mark.parametrize("line", ["EGFR: N/A", "EGFR: --", "ALK: –", "EGFR: [blank]", "EGFR: None", "EGFR: ?", "EGFR:\nALK: -"])
def test_placeholder_marker_result_is_reported_as_not_available(isolated, line):
    values, status = isolated("biomarkers", line, "BIOMARKERS")
    assert values == []
    assert status == "pending"  # the same handling as "EGFR: unavailable"


def test_json_nulls_in_a_structured_record(isolated):
    raw = json.dumps({"patient_id": "__PID__", "sections": {"BIOMARKER RESULTS": {"EGFR": None, "ALK": "", "KRAS": "-"}}}).encode()
    assert isolated("biomarkers", "", filename="molecular.json", raw=raw)[0] == []


@pytest.mark.parametrize("text", ["Pending documents: none", "Outstanding records pending: N/A"])
def test_empty_pending_list_is_not_a_pending_item(isolated, text):
    values, status = isolated("pending_documentation", text, "RECORDS")
    assert values == [] and status == "none_identified"


# ---------------------------------------------------------------- 6. marker names in any case
@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("her2: positive", "HER2: positive"),
        ("pd-l1: 50%", "PD-L1: 50%"),
        ("Kras: G12C detected", "KRAS: G12C detected"),
        ("er: positive", "ER: positive"),
        ("ER: Positive", "ER: Positive"),
    ],
)
def test_marker_lines_in_any_case_use_the_canonical_name(isolated, line, expected):
    assert isolated("biomarkers", line, "BIOMARKERS")[0] == [expected]


def test_lower_case_er_and_pr_in_prose_are_not_markers():
    assert find_markers("Seen in the er after a fall; pr notes reviewed.") == []
    assert [m[0] for m in find_markers("er: positive\npr: negative")] == ["ER", "PR"]
    assert [m[0] for m in find_markers("egfr and Braf were sent out")] == ["EGFR", "BRAF"]
    assert canonical_marker("ki-67") == "Ki-67"


def test_guardrail_reads_lower_case_evidence():
    evidence = "egfr: negative"
    chunk_ctx = GuardrailContext("T-1", {"c1"}, {"c1": evidence}, {"biomarkers": "documented"}, evidence)
    assert check_statement("biomarkers", "Biomarker report: EGFR: negative", ["c1"], chunk_ctx) == []
    assert check_statement("biomarkers", "Biomarker report: EGFR: positive", ["c1"], chunk_ctx) != []
    assert marker_results("egfr: negative") == {"EGFR": {"negative"}}



# ---------------------------------------------------------------- 7 and 8. offline no-answer rule
def test_offline_abstention_says_the_query_shared_no_word(container):
    # 'how many infusion rounds were given' is answerable (cycles of chemotherapy) but shares no
    # word with the records; the hashing embedder cannot tell it from an off-topic question.
    res = container.retrieval.retrieve("ONC-1006", "how many infusion rounds were given", "hybrid")
    assert res.no_answer and res.hits == []
    assert any("shares no word" in w for w in res.warnings)
    worded = container.retrieval.retrieve("ONC-1006", "how many cycles of chemotherapy were given", "hybrid")
    assert not worded.no_answer and not any("shares no word" in w for w in worded.warnings)


# ---------------------------------------------------------------- follow-up: -ing / -ed stemming
def test_stemming_joins_ing_and_ed_forms():
    assert tokenize("testing ordered findings") == ["test", "order", "find"]
    assert tokenize("test order finding") == ["test", "order", "find"]
    assert tokenize("need during string bed") == ["need", "during", "string", "bed"]  # too short to strip


def test_query_sharing_only_a_stem_is_answered(container):
    # 'inherited gene test' against 'BRCA1 and BRCA2 testing has been ordered' (q25 in the eval set)
    res = container.retrieval.retrieve("ONC-1004", "inherited gene test", "hybrid")
    assert not res.no_answer
    assert any(h.chunk.section == "COMMENT" for h in res.hits)


def test_coverage_reason_uses_the_statements_own_words():
    gaps, total = coverage_gaps("Treatment was tolerated well.", "Completed four cycles of chemotherapy.")
    assert gaps == ["tolerated", "well"] and total == 2
