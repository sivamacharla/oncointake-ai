import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from tests.conftest import make_settings,offline_embedder,FakeReranker
from app.main import create_app
from fastapi.testclient import TestClient
from app.retrieval.embeddings import CachedEmbedder,HashingEmbedder
from app.retrieval.fusion import reciprocal_rank_fusion
class TestIntegration(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.client_context=TestClient(create_app(make_settings(),embedder=offline_embedder(),reranker=FakeReranker(),use_llm_from_settings=False))
  cls.client=cls.client_context.__enter__()
 @classmethod
 def tearDownClass(cls): cls.client_context.__exit__(None,None,None)
 def upload(self,name,body):
  r=self.client.post("/api/patients/ONC-1006/documents",files={"file":(name,body,"text/plain")})
  self.assertEqual(r.status_code,202)
  return self.client.get("/api/jobs/"+r.json()["job_id"]).json()
 def test_01_unrelated_query_no_hits(self):
  r=self.client.post("/api/retrieval/search",json={"patient_id":"ONC-1001","query":"zxqvplmnbzxqvplmnb","strategy":"hybrid"})
  self.assertEqual(r.status_code,200)
  self.assertEqual(r.json()["hits"],[])
 def test_02_zero_vector_weight(self):
  result=reciprocal_rank_fusion({"bm25":["a"],"vector":["b"]},weights={"bm25":1,"vector":0})
  self.assertEqual([x[0] for x in result],["a"])
 def test_03_zero_cache_disables_caching(self):
  cache=CachedEmbedder(HashingEmbedder(),max_size=0)
  cache.embed(["test"])
  self.assertEqual(cache.stats()["size"],0)
 def test_04_conflicting_patient_header(self):
  job=self.upload("conflicting_id.txt",b"PATIENT ID: ONC-1002\nPATIENT ID: ONC-1006\n---\nSynthetic unrelated note.")
  self.assertEqual(job["status"],"failed")
 def test_05_scope_all_four_strategies(self):
  for pid in ("ONC-1001","ONC-1002"):
   r=self.client.post("/api/retrieval/compare",json={"patient_id":pid,"query":"stage diagnosis","top_k":50})
   self.assertEqual(r.status_code,200)
   for result in r.json()["results"].values():
    self.assertTrue(all(h["chunk"]["patient_id"]==pid for h in result["hits"]))
 def test_06_invalid_request_bounds(self):
  for req in [{"query":"   "},{"top_k":0},{"top_k":51},{"query":"x"*501}]:
   r=self.client.post("/api/retrieval/search",json={"patient_id":"ONC-1001","query":"stage",**req})
   self.assertEqual(r.status_code,422)
 def test_07_negated_stage_ingestion_end_to_end(self):
  j=self.upload("negated_stage.txt",b"PATIENT ID: ONC-1006\nDATE: 2026-12-16\n---\nASSESSMENT:\nStage IV was ruled out.")
  self.assertEqual(j["status"],"completed")
  r=self.client.get("/api/patients/ONC-1006/intake",params={"strategy":"bm25"})
  self.assertEqual(r.status_code,200)
  f=next(x for x in r.json()["fields"] if x["field"]=="stage")
  self.assertFalse(any(v["value"]=="Stage IV" for v in f["values"]))
 def test_08_unrelated_new_result_keeps_pending_marker(self):
  from app.models import Chunk
  from app.onboarding.extract import extract_biomarkers
  from app.onboarding.fields import FIELD_SPECS
  def c(cid,date,text):
   return Chunk(chunk_id=cid,doc_id=cid,patient_id="ONC-1006",document_type="biomarker_report",title=cid,date=date,section="BIOMARKERS",chunk_index=0,text=text)
  pending=c("a","2026-01-01","EGFR: pending")
  value=c("b","2026-01-02","HER2: negative")
  spec=next(s for s in FIELD_SPECS if s.name=="biomarkers")
  engine=self.client.app.state.container.engine
  field,_,_,_=engine._resolve(spec,[*extract_biomarkers(pending),*extract_biomarkers(value)],["a","b"])
  self.assertEqual(field.status,"pending")
  self.assertTrue(any("EGFR" in p.value for p in field.pending_items))
 def test_09_same_marker_later_result_resolves_pending(self):
  from app.models import Chunk
  from app.onboarding.extract import extract_biomarkers
  from app.onboarding.fields import FIELD_SPECS
  def c(cid,date,text):
   return Chunk(chunk_id=cid,doc_id=cid,patient_id="ONC-1006",document_type="biomarker_report",title=cid,date=date,section="BIOMARKERS",chunk_index=0,text=text)
  spec=next(s for s in FIELD_SPECS if s.name=="biomarkers")
  engine=self.client.app.state.container.engine
  field,_,_,_=engine._resolve(spec,[*extract_biomarkers(c("a","2026-01-01","EGFR: pending")),*extract_biomarkers(c("b","2026-01-02","EGFR: negative"))],["a","b"])
  self.assertEqual(field.status,"documented")
 def test_10_duplicate_rankings_ndcg_bounded(self):
  from app.evaluation.metrics import ndcg_at_k
  self.assertLessEqual(ndcg_at_k(["a","a"],{"a"},2),1.0)
if __name__=="__main__": unittest.main(verbosity=2)
