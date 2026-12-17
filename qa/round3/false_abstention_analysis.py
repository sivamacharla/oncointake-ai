# Run from backend/: python ../qa/round3/false_abstention_analysis.py  (loads the real MiniLM model; writes nothing else)
"""The five answerable queries the offline configuration still refuses (q12, q31, q37, q39, q41).

For each query:
  - its content words after stop-word removal and stemming, and which of them occur anywhere in
    the patient's records (BM25 and the offline no-answer rule can only use these);
  - the closest record word to each query word by character trigrams (would a better stemmer or
    fuzzy matching connect them?);
  - where the labelled passage ranks under the hashing embedder with the no-answer rule off, and
    its cosine there;
  - where it ranks under MiniLM, its cosine, and the margin over MiniLM's calibrated floor;
and, for comparison, the top cosine of every off-topic query under both embedders.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from app.config import Settings  # noqa: E402
from app.container import build_container  # noqa: E402
from app.retrieval.embeddings import CachedEmbedder, HashingEmbedder, build_embedder  # noqa: E402
from app.retrieval.rerank import build_reranker  # noqa: E402
from app.retrieval.text import tokenize  # noqa: E402

IDS = ["q12", "q31", "q37", "q39", "q41"]
dataset = json.loads(Path("data/eval/eval_dataset.json").read_text(encoding="utf-8"))
queries = {q["id"]: q for q in dataset["retrieval_queries"]}
calibration = json.loads(Path("data/eval/retrieval_calibration.json").read_text(encoding="utf-8"))

s = Settings(embedding_backend="hashing", reranker_enabled=False, log_level="WARNING", llm_provider="offline")
c = build_container(s, embedder=CachedEmbedder(HashingEmbedder(s.hashing_dim), 5000), reranker=build_reranker(False, s.reranker_model)[0],
                    use_llm_from_settings=False, seed=True)
real = Settings(log_level="WARNING", llm_provider="offline")
minilm, _ = build_embedder(real.embedding_backend, real.embedding_model, real.embedding_batch_size, real.embedding_cache_size, real.hashing_dim)
hashing = c.embedder
floor = calibration["embedders"].get(minilm.name, {}).get("vector_min_score")


def grams(word: str) -> set[str]:
    padded = f"#{word}#"
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def ranking(embedder, pid: str, text: str) -> tuple[list[str], np.ndarray]:
    chunks = c.kb.chunks_for(pid)
    scores = embedder.embed([ch.search_text for ch in chunks]) @ embedder.embed([text])[0]
    order = np.argsort(-scores)
    keys, seen, best = [], set(), []
    for i in order:  # rank sections, as the evaluation does
        key = f"{chunks[i].doc_id}::{chunks[i].section}"
        if key not in seen:
            seen.add(key)
            keys.append(key)
            best.append(float(scores[i]))
    return keys, np.array(best)


out = {"minilm_floor": floor, "queries": [], "off_topic": []}
for qid in IDS:
    q = queries[qid]
    pid = q["patient_id"]
    vocab = c.kb.bm25(pid).df
    words = tokenize(q["query"])
    nearest = {}
    for w in words:
        best = max(((len(grams(w) & grams(v)) / len(grams(w) | grams(v)), v) for v in vocab), default=(0.0, ""))
        nearest[w] = [best[1], round(best[0], 2)]
    row = {"id": qid, "query": q["query"], "patient_id": pid, "relevant": q["relevant"],
           "content_words": words, "words_in_records": [w for w in words if w in vocab], "nearest_record_word": nearest,
           "relevant_text": [ch.text[:160] for ch in c.kb.chunks_for(pid) if f"{ch.doc_id}::{ch.section}" in q["relevant"]],
           "bm25_hits": len(c.kb.bm25(pid).search(q["query"], 10))}
    for name, emb in (("hashing", hashing), ("minilm", minilm)):
        keys, scores = ranking(emb, pid, q["query"])
        rank = min((keys.index(r) + 1 for r in q["relevant"] if r in keys), default=None)
        row[name] = {"relevant_rank": rank, "relevant_cosine": round(float(scores[rank - 1]), 4) if rank else None,
                     "top1_cosine": round(float(scores[0]), 4), "sections": len(keys)}
    if floor is not None and row["minilm"]["relevant_cosine"] is not None:
        row["minilm"]["margin_over_floor"] = round(row["minilm"]["relevant_cosine"] - floor, 4)
    out["queries"].append(row)

for q in dataset["no_answer_queries"]:
    row = {"id": q["id"], "split": q["split"], "query": q["query"]}
    for name, emb in (("hashing", hashing), ("minilm", minilm)):
        _, scores = ranking(emb, q["patient_id"], q["query"])
        row[f"{name}_top1_cosine"] = round(float(scores[0]), 4)
    row["shared_content_words"] = sum(t in c.kb.bm25(q["patient_id"]).df for t in tokenize(q["query"]))
    out["off_topic"].append(row)

print(json.dumps(out, indent=1))
