import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app.models import Chunk
from app.onboarding.extract import extract_diagnosis, extract_stage, extract_treatment, extract_biomarkers, extract_pending_documents
from app.llm.guardrails import GuardrailContext, check_statement, check_question
from app.ingestion.extract import extract_document
from app.ingestion.metadata import split_header
from app.ingestion.chunking import chunk_pages
from app.errors import IngestionError
from app.retrieval.bm25 import BM25Index
from app.retrieval.fusion import reciprocal_rank_fusion
def chunk(text, section="ASSESSMENT",pid="TEST-A",cid="c1"):
 return Chunk(chunk_id=cid,doc_id="doc",patient_id=pid,document_type="other",title="Synthetic test note",section=section,chunk_index=0,text=text)
def ctx(text,status="documented",field="biomarkers"):
 return GuardrailContext("TEST-A",{"c1"},{"c1":text},{field:status},text)
def extract(name,data):
 return extract_document(name,data,max_bytes=1000,max_pages=2,max_chars=1000)
class EdgeCases(unittest.TestCase):
 def test_01_documented_stage(self):
  self.assertEqual([x.value for x in extract_stage(chunk("Stage II."))],["Stage II"])
 def test_02_negated_stage(self):
  self.assertEqual(list(extract_stage(chunk("Stage IV was ruled out."))),[])
 def test_03_stage_hypothetical(self):
  self.assertEqual(list(extract_stage(chunk("If Stage III is confirmed, staging will be reviewed."))),[])
 def test_04_family_history_is_not_diagnosis(self):
  self.assertEqual(list(extract_diagnosis(chunk("Family history: mother diagnosed with breast cancer."))),[])
 def test_05_uncertain_diagnosis(self):
  self.assertEqual(list(extract_diagnosis(chunk("Possible lung cancer; diagnosis not confirmed."))),[])
 def test_06_negated_received_treatment(self):
  self.assertEqual(list(extract_treatment(chunk("The patient has not received chemotherapy.","TREATMENT HISTORY"))),[])
 def test_07_unknown_biomarker(self):
  self.assertFalse(any(x.kind=="value" for x in extract_biomarkers(chunk("EGFR: unknown","BIOMARKERS"))))
 def test_08_biomarker_unavailable(self):
  self.assertFalse(any(x.kind=="value" for x in extract_biomarkers(chunk("HER2: not available","BIOMARKERS"))))
 def test_09_biomarker_pending_ok(self):
  self.assertEqual([x.kind for x in extract_biomarkers(chunk("EGFR: pending","BIOMARKERS"))],["pending"])
 def test_10_completed_pending_word(self):
  self.assertEqual(list(extract_pending_documents(chunk("The requested report has been received."))),[])
 def test_11_term_pair_swap(self):
  self.assertTrue(check_statement("biomarkers","EGFR: positive",["c1"],ctx("EGFR: negative. HER2: positive.")))
 def test_12_negated_statement(self):
  self.assertTrue(check_statement("stage","Stage IV is confirmed.",["c1"],ctx("Stage IV was ruled out.",field="stage")))
 def test_13_missing_field_hallucination(self):
  self.assertTrue(check_statement("biomarkers","No records found. Result is abnormal.",[],ctx("",status="missing")))
 def test_14_incomplete_conflict_disclosure(self):
  self.assertTrue(check_statement("stage","There is a conflict. Stage II.",["c1"],ctx("Stage II. Stage III.",status="conflict",field="stage")))
 def test_15_invalid_citation_rejected(self):
  self.assertTrue(check_statement("biomarkers","EGFR: positive",["foreign"],ctx("EGFR: positive")))
 def test_16_wrong_field_citation(self):
  self.assertTrue(check_statement("stage","Documented in chart.",["c1"],ctx("EGFR: positive.",field="stage")))
 def test_17_missing_field_abstains(self):
  self.assertEqual(check_statement("biomarkers","No records found.",[],ctx("",status="missing")),[])
 def test_18_resolved_followup_rejected(self):
  self.assertTrue(check_question("biomarkers","Can you provide more details?",[],ctx("EGFR: positive")))
 def test_19_binary_text_rejected(self):
  with self.assertRaises(IngestionError): extract("err.txt",b"abc\x00def")
 def test_20_empty_rejected(self):
  with self.assertRaises(IngestionError): extract("empty.txt",b"  ")
 def test_21_malformed_json_rejected(self):
  with self.assertRaises(IngestionError): extract("broken.json",b"{")
 def test_22_duplicate_json_keys_rejected(self):
  with self.assertRaises(IngestionError): extract("dupe.json",b'{"patient_id":"TEST-B","patient_id":"TEST-A","sections":{"stage":"Stage II"}}')
 def test_23_duplicate_header_ids(self):
  with self.assertRaises((IngestionError,ValueError)): split_header("PATIENT ID: TEST-B\nPATIENT ID: TEST-A\n---\nStage II")
 def test_24_chunk_page_provenance(self):
  spans=chunk_pages([(1,"NOTE:\nSame text"),(2,"NOTE:\nSame text")],200,10)
  self.assertEqual({p for s in spans for p in (s.page_start,s.page_end)},{1,2})
 def test_25_chunk_length(self):
  spans=chunk_pages([(1,"x"*1000)],200,10)
  self.assertTrue(all(len(s.text)<=200 for s in spans))
 def test_26_chunk_content_preserved(self):
  spans=chunk_pages([(1,"x"*1000)],200,0)
  self.assertEqual(sum(len(s.text) for s in spans),1000)
 def test_27_bm25_no_match(self):
  ind=BM25Index([chunk("Stage II.")],1.5,0.75)
  self.assertEqual(ind.search("unrelatedaardvark",5),[])
 def test_28_oversize_rejected(self):
  with self.assertRaises(IngestionError): extract("large.txt",b"x"*1001)
if __name__=="__main__":unittest.main(verbosity=2)
