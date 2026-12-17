"""Run from backend with python /path/to/test_intake_variants.py"""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app.container import build_container
from app.models import PatientInfo
from tests.conftest import make_settings,offline_embedder,FakeReranker

class IntakeVariants(unittest.TestCase):
    def check_note(self,field,text,expected,section="ASSESSMENT"):
        c=build_container(make_settings(),embedder=offline_embedder(),reranker=FakeReranker(),use_llm_from_settings=False,seed=False)
        self.addCleanup(c.vector_store.client.close)
        c.kb.register_patient(PatientInfo(patient_id="TEST",label="Synthetic",scenario="Isolated note"))
        c.ingestion.ingest("TEST","note.txt",f"PATIENT ID: TEST\n---\n{section}:\n{text}".encode())
        intake=c.engine.build_intake("TEST","bm25")
        f=next(f for f in intake.fields if f.field==field)
        summary=next(s.text for s in c.generator.generate(intake,"offline").statements if s.field==field)
        print(self._testMethodName, f.status, summary)
        self.assertEqual([v.value for v in f.values],expected,summary)

    def test_kidney_stage(self): self.check_note("stage","Stage III chronic kidney disease.",[])
    def test_possibility(self): self.check_note("stage","Stage IV remains a possibility.",[])
    def test_family_after(self): self.check_note("diagnosis","Breast cancer diagnosed in mother.",[],"DIAGNOSIS")
    def test_null(self): self.check_note("biomarkers","EGFR: null",[],"BIOMARKERS")
    def test_dash(self): self.check_note("biomarkers","EGFR: —",[],"BIOMARKERS")
    def test_family_marker(self): self.check_note("biomarkers","EGFR: positive (mother only)",[],"BIOMARKERS")
    def test_lowercase(self): self.check_note("biomarkers","egfr: negative",["EGFR: negative"],"BIOMARKERS")
    def test_mixed(self): self.check_note("stage","Stage II confirmed, but Stage IV was ruled out.",["Stage II"])
    def test_numeric(self): self.check_note("stage","Stage 2B.",["Stage IIB"])
    def test_pending(self): self.check_note("biomarkers","EGFR: pending",[],"BIOMARKERS")
    def test_explicit(self): self.check_note("biomarkers","EGFR: negative",["EGFR: negative"],"BIOMARKERS")
    def test_excluded(self): self.check_note("stage","Stage IV cannot be excluded.",[])
if __name__=="__main__": unittest.main(verbosity=2)
