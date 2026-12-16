import unittest
from rag import retrieve,intake,RECORDS

class RagTests(unittest.TestCase):
    def field(self,case,field):
        return next(f for f in intake(case)["fields"] if f["field"]==field)
    def test_case_isolation(self):
        for case in ["A","B"]:
            self.assertTrue(all(d.case==case for d,_ in retrieve(case,"cancer stage pathology",10)))
    def test_conflict_not_silently_resolved(self):
        f=self.field("A","stage")
        self.assertEqual(f["status"],"conflict")
        self.assertEqual({e["id"] for e in f["evidence"]},{"A2","A5"})
        self.assertTrue(f["follow_up"])
    def test_missing_abstention(self):
        f=self.field("A","biomarkers")
        self.assertEqual(f["status"],"missing")
        self.assertEqual(f["evidence"],[])
    def test_pending(self):
        self.assertEqual(self.field("B","biomarkers")["status"],"incomplete")
    def test_citations_grounded(self):
        known={d.id:d for d in RECORDS}
        for case in ["A","B"]:
            for f in intake(case)["fields"]:
                for e in f["evidence"]:
                    self.assertEqual(known[e["id"]].case,case)
                    self.assertEqual(known[e["id"]].value,e["value"])
                    self.assertIn(e["value"],f["summary"])
    def test_no_evidence(self):
        self.assertEqual(retrieve("A","unrelated aardvark"),[])
    def test_unknown_case(self):
        with self.assertRaises(ValueError): intake("unknown")
    def test_retrieval_top_hits(self):
        for case,q,expected in [("A","pathology breast cancer","A1"),("B","biomarker lab pending","B3"),("A","treatment medication reconciliation","A3")]:
            self.assertEqual(retrieve(case,q)[0][0].id,expected)
    def test_followups_only_unresolved(self):
        for case in ["A","B"]:
            for f in intake(case)["fields"]:
                self.assertEqual(bool(f["follow_up"]),f["status"]!="documented")

if __name__=="__main__": unittest.main()
