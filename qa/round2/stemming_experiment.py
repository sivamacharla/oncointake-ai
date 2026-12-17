# Run from backend/: python ../qa/round2/stemming_experiment.py [--ing-ed]
"""Experiment only: would also stripping -ing / -ed change the offline results?

The shipped tokenizer stems plurals only, so "test" (q25) does not match "testing" in the record.
With --ing-ed the stemmer is patched in memory for this run. Nothing is written and the shipped
tokenizer is unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import app.retrieval.text as text  # noqa: E402
from app.config import Settings  # noqa: E402
from app.evaluation.runner import run_evaluation  # noqa: E402
from app.retrieval.embeddings import build_embedder  # noqa: E402
from app.retrieval.rerank import build_reranker  # noqa: E402

plural_stem = text.stem


def stem_ing_ed(token: str) -> str:
    token = plural_stem(token)
    for suffix in ("ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


if "--ing-ed" in sys.argv:
    text.tokenize.__globals__["stem"] = stem_ing_ed

s = Settings(embedding_backend="hashing", reranker_enabled=False, log_level="WARNING", llm_provider="offline")
emb, _ = build_embedder(s.embedding_backend, s.embedding_model, s.embedding_batch_size, s.embedding_cache_size, s.hashing_dim)
r = run_evaluation(s, emb, build_reranker(False, s.reranker_model)[0], write=False)
for k, v in r["retrieval"].items():
    print(k, "R@5", v["recall_at_k"], "MRR", v["mrr"], "| off-topic abstained: test", v["no_answer"]["test"]["abstained"],
          "calibration", v["no_answer"]["calibration"]["abstained"], "| answerable false abstentions", v["answerable_false_abstentions"])
print("intake field-status accuracy", {k: v["field_status_accuracy"] for k, v in r["intake"].items()})
