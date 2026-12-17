# Run from backend/: python ../qa/after/threshold_ablation.py  (real models; writes nothing to eval_results)
"""Real-model retrieval with relevance thresholds off vs on, to attribute the metric change."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from app.config import Settings
from app.retrieval.embeddings import build_embedder
from app.retrieval.rerank import build_reranker
from app.evaluation.runner import run_evaluation
out = {}
for enabled in (False, True):
    s = Settings(relevance_thresholds_enabled=enabled, log_level="WARNING", llm_provider="offline")
    emb, _ = build_embedder(s.embedding_backend, s.embedding_model, s.embedding_batch_size, s.embedding_cache_size, s.hashing_dim)
    rr, _ = build_reranker(s.reranker_enabled, s.reranker_model)
    r = run_evaluation(s, emb, rr, write=False)
    out[str(enabled)] = {k: {m: v[m] for m in ("precision_at_k","recall_at_k","mrr","ndcg_at_k","hit_rate_at_1")} | {"no_answer_test": v["no_answer"]["test"]["abstained"], "false_abst": v["answerable_false_abstentions"]} for k, v in r["retrieval"].items()}
print(json.dumps(out, indent=1))
