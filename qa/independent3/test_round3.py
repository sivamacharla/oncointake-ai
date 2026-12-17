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

    def test_renal(self): self.check_note("stage","CKD stage 3.",[])
    def test_other_condition(self): self.check_note("stage","Stage II acute kidney injury.",[])
    def test_possibility(self): self.check_note("stage","Stage III has yet to be confirmed.",[])
    def test_disputed(self): self.check_note("stage","Stage IV was entered in error.",[])
    def test_relative(self): self.check_note("diagnosis","Lung cancer diagnosed in father.",[],"DIAGNOSIS")
    def test_normal(self): self.check_note("stage","Stage IIIA lung adenocarcinoma.",["Stage IIIA"])
    def test_uncertain_marker(self): self.check_note("biomarkers","EGFR: possibly positive",[],"BIOMARKERS")
    def test_withdrawn_marker(self): self.check_note("biomarkers","EGFR: positive (entered in error)",[],"BIOMARKERS")
    def test_case(self): self.check_note("biomarkers","eGfR: negative",["EGFR: negative"],"BIOMARKERS")
    def test_unavailable(self): self.check_note("biomarkers","EGFR: N/A",[],"BIOMARKERS")
    def test_mixed(self): self.check_note("stage","Stage III CKD and Stage II breast cancer.",["Stage II"])
    def test_question(self): self.check_note("stage","Stage IV?",[])
if __name__=="__main__": unittest.main(verbosity=2)
