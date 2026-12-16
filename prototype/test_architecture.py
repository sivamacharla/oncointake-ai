"""Test cases for each stage of the system architecture plan.

    1. Patient onboarding & medical records
    2. Patient-scoped retrieval
    3. Evidence validation
    4. RAG processing (grounded summaries)
    5. Intelligent follow-up questions
    6. Structured intake summary

Run all tests with:  python -m unittest -v
"""
import json
import threading
import unittest
import urllib.error
import urllib.request
from datetime import date
from http.server import ThreadingHTTPServer

from app import Handler
from llm_demo import validate_order
from rag import QUERIES, QUESTIONS, RECORDS, Chunk, intake, retrieve

FIELDS = ["diagnosis", "stage", "treatment", "biomarkers", "goal"]
STATUSES = {"documented", "conflict", "missing", "incomplete"}


def get_field(case, name, records=RECORDS):
    return next(f for f in intake(case, records=records)["fields"] if f["field"] == name)


class Stage1_PatientRecords(unittest.TestCase):
    """Patient onboarding & medical records: the synthetic data is well formed."""

    def test_record_ids_are_unique(self):
        ids = [r.id for r in RECORDS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_record_has_all_values_filled(self):
        for r in RECORDS:
            for name in ("id", "case", "source", "date", "field", "value", "text"):
                self.assertTrue(getattr(r, name).strip(), f"{r.id} has an empty {name}")

    def test_record_id_matches_its_patient_case(self):
        for r in RECORDS:
            self.assertTrue(r.id.startswith(r.case), r.id)

    def test_record_dates_are_valid(self):
        for r in RECORDS:
            date.fromisoformat(r.date)  # raises ValueError on a bad date

    def test_every_record_field_is_a_known_intake_field(self):
        for r in RECORDS:
            self.assertIn(r.field, QUERIES, r.id)

    def test_every_intake_field_has_a_query_and_a_question(self):
        self.assertEqual(list(QUERIES), FIELDS)
        self.assertEqual(set(QUESTIONS), set(QUERIES))

    def test_records_are_labelled_fictional(self):
        for r in RECORDS:
            self.assertTrue(r.source.startswith("Fictional"), r.id)


class Stage2_PatientScopedRetrieval(unittest.TestCase):
    """Metadata filtering and BM25 search."""

    def test_other_patients_words_never_leak_in(self):
        # "lung" only appears in case B, so searching case A must return only A records.
        hits = retrieve("A", "lung cancer")
        self.assertTrue(hits)
        self.assertTrue(all(d.case == "A" for d, _ in hits))

    def test_unknown_patient_returns_nothing(self):
        self.assertEqual(retrieve("Z", "stage"), [])

    def test_empty_query_returns_nothing(self):
        self.assertEqual(retrieve("A", ""), [])

    def test_search_ignores_upper_and_lower_case(self):
        self.assertEqual(retrieve("A", "PATHOLOGY Diagnosis"), retrieve("A", "pathology diagnosis"))

    def test_k_limits_number_of_results(self):
        self.assertEqual(len(retrieve("A", "note stage cancer", k=2)), 2)
        self.assertEqual(retrieve("A", "stage", k=0), [])
        self.assertEqual(retrieve("A", "stage", k=-1), [])

    def test_results_sorted_best_first_with_positive_scores(self):
        scores = [s for _, s in retrieve("A", "stage referral note oncology")]
        self.assertTrue(scores)
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(s > 0 for s in scores))

    def test_equal_scores_are_ordered_by_record_id(self):
        recs = [
            Chunk("X2", "X", "Fictional note", "2026-01-01", "stage", "Stage I", "Stage I documented."),
            Chunk("X1", "X", "Fictional note", "2026-01-01", "stage", "Stage I", "Stage I documented."),
        ]
        self.assertEqual([d.id for d, _ in retrieve("X", "stage", records=recs)], ["X1", "X2"])


class Stage3_EvidenceValidation(unittest.TestCase):
    """Detect missing or conflicting information."""

    def statuses(self, case, records=RECORDS):
        return {f["field"]: f["status"] for f in intake(case, records=records)["fields"]}

    def test_case_a_field_statuses(self):
        self.assertEqual(self.statuses("A"), {
            "diagnosis": "documented", "stage": "conflict", "treatment": "documented",
            "biomarkers": "missing", "goal": "documented"})

    def test_case_b_field_statuses(self):
        self.assertEqual(self.statuses("B"), {
            "diagnosis": "documented", "stage": "documented", "treatment": "incomplete",
            "biomarkers": "incomplete", "goal": "documented"})

    def test_documented_count(self):
        self.assertEqual(intake("A")["documented_count"], 3)
        self.assertEqual(intake("B")["documented_count"], 3)

    def test_conflict_keeps_both_values(self):
        f = get_field("A", "stage")
        self.assertEqual({e["value"] for e in f["evidence"]}, {"Stage II", "Stage III"})
        self.assertTrue(f["summary"].startswith("Conflicting documentation"))

    def test_unavailable_details_marked_incomplete(self):
        f = get_field("B", "treatment")
        self.assertEqual(f["status"], "incomplete")
        self.assertEqual([e["id"] for e in f["evidence"]], ["B5"])

    def test_repeated_same_value_is_not_a_conflict(self):
        recs = [
            Chunk("D1", "D", "Fictional oncology consult", "2026-12-01", "stage", "Stage II", "Oncology consult documents stage II."),
            Chunk("D2", "D", "Fictional referral note", "2026-12-02", "stage", "Stage II", "Referral note lists stage II."),
        ]
        f = get_field("D", "stage", records=recs)
        self.assertEqual(f["status"], "documented")
        self.assertEqual(f["summary"], "Stage II")
        self.assertEqual(len(f["evidence"]), 2)

    def test_biomarker_record_without_search_words_is_found(self):
        # "HER2 positive" shares no words with the biomarker query. It used to be marked missing.
        recs = [Chunk("C1", "C", "Fictional pathology note", "2026-12-01", "biomarkers", "HER2 positive", "HER2 positive on immunohistochemistry.")]
        f = get_field("C", "biomarkers", records=recs)
        self.assertEqual(f["status"], "documented")
        self.assertEqual(f["summary"], "HER2 positive")
        self.assertEqual([e["id"] for e in f["evidence"]], ["C1"])

    def test_record_for_any_field_is_never_reported_missing(self):
        for field in FIELDS:
            with self.subTest(field=field):
                recs = [Chunk("G1", "G", "Fictional note", "2026-12-01", field, "Value xyz", "Zzz qqq.")]
                f = get_field("G", field, records=recs)
                self.assertNotEqual(f["status"], "missing")
                self.assertEqual([e["id"] for e in f["evidence"]], ["G1"])

    def test_fields_without_records_are_missing_not_guessed(self):
        recs = [Chunk("E1", "E", "Fictional pathology note", "2026-12-01", "diagnosis", "Lung cancer", "Pathology note records diagnosis: lung cancer.")]
        for f in intake("E", records=recs)["fields"]:
            if f["field"] != "diagnosis":
                self.assertEqual(f["status"], "missing")
                self.assertEqual(f["evidence"], [])
                self.assertEqual(f["summary"], "No supporting record found.")


class Stage4_GroundedSummaries(unittest.TestCase):
    """RAG processing: every summary comes from retrieved evidence."""

    def test_documented_summary_is_the_cited_value(self):
        for case in "AB":
            for f in intake(case)["fields"]:
                if f["status"] == "documented":
                    self.assertEqual({e["value"] for e in f["evidence"]}, {f["summary"]})

    def test_evidence_belongs_to_the_field_it_supports(self):
        for case in "AB":
            for f in intake(case)["fields"]:
                for e in f["evidence"]:
                    self.assertEqual(e["field"], f["field"])

    def test_citation_copies_the_record_exactly(self):
        known = {r.id: r for r in RECORDS}
        for case in "AB":
            for f in intake(case)["fields"]:
                for e in f["evidence"]:
                    r = known[e["id"]]
                    self.assertEqual((e["source"], e["date"], e["text"]), (r.source, r.date, r.text))

    def test_every_citation_has_a_positive_score(self):
        for case in "AB":
            for f in intake(case)["fields"]:
                self.assertTrue(all(e["score"] > 0 for e in f["evidence"]))

    def test_overall_summary_lists_every_field(self):
        data = intake("A")
        for f in data["fields"]:
            self.assertIn(f'{f["field"]}: {f["summary"]}', data["summary"])

    def test_same_input_gives_same_output(self):
        self.assertEqual(intake("A"), intake("A"))
        self.assertEqual(intake("B"), intake("B"))

    def test_disclaimer_is_always_included(self):
        for case in "AB":
            self.assertIn("not medical advice", intake(case)["disclaimer"])


class Stage5_FollowUpQuestions(unittest.TestCase):
    """Ask only for unresolved information, using approved questions."""

    def questions(self, case, records=RECORDS):
        return {f["field"]: f["follow_up"] for f in intake(case, records=records)["fields"] if f["follow_up"]}

    def test_case_a_asks_about_stage_and_biomarkers_only(self):
        self.assertEqual(set(self.questions("A")), {"stage", "biomarkers"})

    def test_case_b_asks_about_treatment_and_biomarkers_only(self):
        self.assertEqual(set(self.questions("B")), {"treatment", "biomarkers"})

    def test_questions_are_prewritten_not_generated(self):
        for case in "AB":
            for field, question in self.questions(case).items():
                self.assertEqual(question, QUESTIONS[field])

    def test_fully_documented_patient_gets_no_questions(self):
        recs = [
            Chunk("F1", "F", "Fictional pathology note", "2026-12-01", "diagnosis", "Breast cancer", "Pathology note records breast cancer."),
            Chunk("F2", "F", "Fictional oncology consult", "2026-12-02", "stage", "Stage I", "Oncology consult documents stage I."),
            Chunk("F3", "F", "Fictional treatment history", "2026-12-03", "treatment", "Surgery completed", "Treatment history: surgery completed."),
            Chunk("F4", "F", "Fictional laboratory note", "2026-12-04", "biomarkers", "HER2 negative", "Biomarker result: HER2 negative."),
            Chunk("F5", "F", "Fictional referral note", "2026-12-05", "goal", "Understand next steps", "Patient wants to understand next steps."),
        ]
        self.assertEqual(self.questions("F", records=recs), {})
        self.assertEqual(intake("F", records=recs)["documented_count"], 5)

    # Optional LLM step: the model may only reorder the questions, never change them.
    def test_model_may_reorder_questions(self):
        self.assertEqual(validate_order(intake("A"), '{"order":["biomarkers","stage"]}'), ["biomarkers", "stage"])

    def test_model_must_not_drop_a_question(self):
        with self.assertRaises(ValueError):
            validate_order(intake("A"), '{"order":["stage"]}')

    def test_model_reply_that_is_not_json_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_order(intake("A"), "Sure! The order is stage, then biomarkers.")

    def test_model_reply_with_wrong_shape_is_rejected(self):
        for raw in ('["stage","biomarkers"]', '{"order":[1,2]}', "{}"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate_order(intake("A"), raw)


class Stage6_StructuredIntakeSummary(unittest.TestCase):
    """The final summary the web app serves: fixed structure, citations, safe errors."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0 = any free port
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def fetch(self, path):
        """Return (status, headers, body) without raising on 4xx errors."""
        try:
            with urllib.request.urlopen(self.base + path, timeout=5) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_homepage_loads(self):
        status, headers, body = self.fetch("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"Intake Evidence Lab", body)

    def test_summary_has_fixed_fields_in_fixed_order(self):
        for case in "AB":
            status, _, body = self.fetch(f"/api/intake?case={case}")
            self.assertEqual(status, 200)
            data = json.loads(body)
            self.assertEqual([f["field"] for f in data["fields"]], FIELDS)
            for f in data["fields"]:
                self.assertEqual(set(f), {"field", "status", "summary", "evidence", "follow_up"})
                self.assertIn(f["status"], STATUSES)

    def test_citations_include_source_and_date(self):
        data = json.loads(self.fetch("/api/intake?case=A")[2])
        for f in data["fields"]:
            for e in f["evidence"]:
                for key in ("id", "source", "date", "text", "score"):
                    self.assertIn(key, e)

    def test_search_endpoint_stays_inside_the_patient(self):
        data = json.loads(self.fetch("/api/search?case=B&q=cancer%20stage")[2])
        self.assertTrue(data["hits"])
        self.assertTrue(all(h["id"].startswith("B") for h in data["hits"]))

    def test_very_long_search_is_handled(self):
        status, _, _ = self.fetch("/api/search?case=A&q=" + "stage%20" * 300)
        self.assertEqual(status, 200)

    def test_unknown_patient_case_gets_clear_error(self):
        status, _, body = self.fetch("/api/intake?case=Z")
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))

    def test_unknown_page_returns_404(self):
        self.assertEqual(self.fetch("/api/nothing")[0], 404)

    def test_patient_data_is_not_cached(self):
        _, headers, _ = self.fetch("/api/intake?case=A")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")


if __name__ == "__main__":
    unittest.main()
