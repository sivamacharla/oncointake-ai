# Run from backend/: python ../qa/round2/hashing_gate_analysis.py  (offline; writes nothing to eval_results)
"""Why offline (hashing) Recall@5 fell from 0.8780 to 0.7927, and whether the six abstentions are wrong.

1. Runs the offline evaluation twice, with the no-answer rule off and on, and lists every
   answerable query that the rule turns into a no-answer (hybrid strategy).
2. For those queries: how many content words they share with the patient's records, how many
   sections the patient has, and the Recall@5 a random ordering of that patient's sections would
   get (each relevant section is in a random top 5 with probability min(5, N) / N).
3. Whether any hashing score separates them from the off-topic queries: top-1 cosine and its
   z-score against the patient's other sections.
4. The real-model (MiniLM) result for the same queries, from eval_results/per_query.csv.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from app.config import Settings  # noqa: E402
from app.container import build_container  # noqa: E402
from app.evaluation.runner import run_evaluation  # noqa: E402
from app.retrieval.embeddings import build_embedder  # noqa: E402
from app.retrieval.rerank import build_reranker  # noqa: E402
from app.retrieval.text import tokenize  # noqa: E402

METRICS = ("recall_at_k", "mrr", "ndcg_at_k", "precision_at_k", "hit_rate_at_1")
out: dict = {"runs": {}}
per_query: dict = {}
for enabled in (False, True):
    s = Settings(relevance_thresholds_enabled=enabled, embedding_backend="hashing", reranker_enabled=False,
                 log_level="WARNING", llm_provider="offline")
    emb, _ = build_embedder(s.embedding_backend, s.embedding_model, s.embedding_batch_size, s.embedding_cache_size, s.hashing_dim)
    rr, _ = build_reranker(False, s.reranker_model)
    with tempfile.TemporaryDirectory() as tmp:  # per-query rows are only written to disk
        r = run_evaluation(s, emb, rr, write=True, out_dir=Path(tmp))
        rows_csv = list(csv.DictReader((Path(tmp) / "per_query.csv").open(encoding="utf-8")))
    out["runs"][f"no_answer_rule_{'on' if enabled else 'off'}"] = {
        k: {m: v[m] for m in METRICS} | {
            "held_out_off_topic_abstained": v["no_answer"]["test"]["abstained"],
            "held_out_off_topic_total": v["no_answer"]["test"]["queries"],
            "answerable_false_abstentions": v["answerable_false_abstentions"],
        }
        for k, v in r["retrieval"].items() if k != "hybrid_rerank"
    }
    per_query[enabled] = {(q["strategy"], q["query_id"]): (float(q["recall_at_k"]), q["no_answer"] == "True") for q in rows_csv}

changed = sorted(qid for (strat, qid), (_, abstained) in per_query[True].items()
                 if strat == "hybrid" and abstained and not per_query[False][(strat, qid)][1])
out["recall_changed_ids"] = sorted({qid for key, (rec, _) in per_query[True].items() if rec != per_query[False][key][0]
                                    for qid in [key[1]]})

s = Settings(embedding_backend="hashing", reranker_enabled=False, log_level="WARNING", llm_provider="offline")
emb, _ = build_embedder(s.embedding_backend, s.embedding_model, s.embedding_batch_size, s.embedding_cache_size, s.hashing_dim)
c = build_container(s, embedder=emb, reranker=build_reranker(False, s.reranker_model)[0], use_llm_from_settings=False, seed=True)
dataset = json.loads((Path("data/eval/eval_dataset.json")).read_text(encoding="utf-8"))
queries = {q["id"]: q for q in dataset["retrieval_queries"]}


def score_profile(pid: str, text: str) -> tuple[float, float, int]:
    chunks = c.kb.chunks_for(pid)
    scores = c.embedder.embed([ch.search_text for ch in chunks]) @ c.embedder.embed([text])[0]
    top = float(scores.max())
    z = (top - float(scores.mean())) / (float(scores.std()) + 1e-9)
    shared = sum(t in c.kb.bm25(pid).df for t in tokenize(text))
    return round(top, 4), round(z, 2), shared


real = {}
real_csv = Path("../eval_results/per_query.csv")
if real_csv.exists():
    for row in csv.DictReader(real_csv.open(encoding="utf-8")):
        real[(row["strategy"], row["query_id"])] = row

rows = []
for qid in changed:
    q = queries[qid]
    sections = {f"{ch.doc_id}::{ch.section}" for ch in c.kb.chunks_for(q["patient_id"])}
    top, z, shared = score_profile(q["patient_id"], q["query"])
    rows.append({
        "id": qid, "type": q["type"], "query": q["query"], "shared_content_words": shared,
        "patient_sections": len(sections),
        "random_order_recall_at_5": round(min(5, len(sections)) / len(sections), 4),
        "hybrid_recall_at_5_rule_off": per_query[False][("hybrid", qid)][0],
        "hybrid_recall_at_5_rule_on": per_query[True][("hybrid", qid)][0],
        "hashing_top1_cosine": top, "hashing_top1_z": z,
        "real_models_hybrid_recall_at_5": float(real[("hybrid", qid)]["recall_at_k"]) if ("hybrid", qid) in real else None,
    })
out["changed_queries"] = rows
out["changed_query_means"] = {
    "random_order_recall_at_5": round(float(np.mean([r["random_order_recall_at_5"] for r in rows])), 4),
    "hybrid_recall_at_5_rule_off": round(float(np.mean([r["hybrid_recall_at_5_rule_off"] for r in rows])), 4),
} if rows else {}
out["off_topic_queries"] = [
    dict(zip(("hashing_top1_cosine", "hashing_top1_z", "shared_content_words"), score_profile(q["patient_id"], q["query"])))
    | {"id": q["id"], "split": q["split"], "query": q["query"]}
    for q in dataset["no_answer_queries"]
]
off = out["off_topic_queries"]
out["score_ranges"] = {
    "changed_answerable": {"cosine": [min(r["hashing_top1_cosine"] for r in rows), max(r["hashing_top1_cosine"] for r in rows)],
                           "z": [min(r["hashing_top1_z"] for r in rows), max(r["hashing_top1_z"] for r in rows)]} if rows else {},
    "off_topic": {"cosine": [min(o["hashing_top1_cosine"] for o in off), max(o["hashing_top1_cosine"] for o in off)],
                  "z": [min(o["hashing_top1_z"] for o in off), max(o["hashing_top1_z"] for o in off)]},
}
print(json.dumps(out, indent=1))
