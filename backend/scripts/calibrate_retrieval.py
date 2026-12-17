"""Measure no-answer rules for retrieval and write data/eval/retrieval_calibration.json.

Dense retrieval always returns its top k, so an unrelated query gets "results". This script
decides, per model, how to recognise a query that has no answer in a patient's records. It uses
the synthetic evaluation set:

  answerable    every labelled retrieval query and its relevant sections
  unanswerable  the CALIBRATION half of no_answer_queries (the 'test' half is held out and only
                used by the evaluation)

Candidate rules for an embedder:
  cosine_floor    drop dense candidates below a cosine floor. ceiling = lowest relevant-section
                  score minus a margin (so no labelled relevant passage is lost); floor = highest
                  unanswerable top score plus a margin. threshold = floor if floor <= ceiling,
                  else ceiling (recall wins).
  lexical_overlap keep dense candidates only if the query shares at least one content word with
                  the patient's records. Meant for the hashing embedder, which is lexical: its
                  cosine is noise when no word is shared.
The rule with the higher Youden's J (answerable queries kept + unanswerable queries rejected - 1)
on the calibration half is used. For the reranker only a score floor is tried; it is used only if
it rejects at least half of the unanswerable queries without losing a relevant passage.

Thresholds measured on 41 + 8 synthetic queries are indicative only. Re-run after changing models,
chunking or data:
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.container import build_container  # noqa: E402
from app.evaluation.metrics import percentile  # noqa: E402
from app.retrieval.embeddings import CachedEmbedder, HashingEmbedder, build_embedder  # noqa: E402
from app.retrieval.rerank import NoopReranker, build_reranker  # noqa: E402
from app.retrieval.text import tokenize  # noqa: E402

MARGIN = {"vector": 0.01, "rerank": 0.5}


def _floor_rule(section_pos: list[float], query_best: list[float], neg: list[float], margin: float) -> dict:
    ceiling = min(section_pos) - margin
    floor = max(neg) + margin
    threshold = floor if floor <= ceiling else ceiling
    kept = sum(b >= threshold for b in query_best) / len(query_best)
    rejected = sum(n < threshold for n in neg) / len(neg)
    return {
        "threshold": round(threshold, 4),
        "answerable_queries_kept": round(kept, 4),
        "relevant_sections_kept": round(sum(p >= threshold for p in section_pos) / len(section_pos), 4),
        "unanswerable_rejected": round(rejected, 4),
        "youden_j": round(kept + rejected - 1, 4),
        "separable": floor <= ceiling,
        "relevant_min": round(min(section_pos), 4),
        "relevant_median": round(percentile(section_pos, 50), 4),
        "unanswerable_max": round(max(neg), 4),
        "unanswerable_median": round(percentile(neg, 50), 4),
    }


def calibrate(embedder: CachedEmbedder, reranker, dataset: dict) -> dict:
    settings = Settings(relevance_thresholds_enabled=False, qdrant_collection="calibration", warm_up_models=False)
    c = build_container(settings, embedder=embedder, reranker=reranker, use_llm_from_settings=False, seed=True)
    try:
        sections: dict[str, list] = {}
        for ch in c.kb.chunks.values():
            sections.setdefault(f"{ch.doc_id}::{ch.section}", []).append(ch)

        def shares_terms(pid: str, query: str) -> bool:
            vocab = c.kb.bm25(pid).df
            return any(t in vocab for t in tokenize(query))

        vsec, vbest, rsec, rbest, lex_pos = [], [], [], [], []
        for q in dataset["retrieval_queries"]:
            qvec = embedder.embed([q["query"]])[0]
            scores = {cid: s for cid, _, s in c.kb.vector_store.search(q["patient_id"], qvec, 1000)}
            per_section = [max(scores.get(ch.chunk_id, -1.0) for ch in sections[ref]) for ref in q["relevant"]]
            vsec += per_section
            vbest.append(max(per_section))
            lex_pos.append(shares_terms(q["patient_id"], q["query"]))
            if reranker.available:
                rs = [max(reranker.score(q["query"], [ch.search_text for ch in sections[ref]])) for ref in q["relevant"]]
                rsec += rs
                rbest.append(max(rs))
        vneg, rneg, lex_neg = [], [], []
        for q in dataset["no_answer_queries"]:
            if q["split"] != "calibration":
                continue
            qvec = embedder.embed([q["query"]])[0]
            vneg.append(max(s for _, _, s in c.kb.vector_store.search(q["patient_id"], qvec, 1000)))
            lex_neg.append(shares_terms(q["patient_id"], q["query"]))
            if reranker.available:
                rneg.append(max(reranker.score(q["query"], [ch.search_text for ch in c.kb.chunks_for(q["patient_id"])])))

        cosine = _floor_rule(vsec, vbest, vneg, MARGIN["vector"])
        kept, rejected = sum(lex_pos) / len(lex_pos), sum(not x for x in lex_neg) / len(lex_neg)
        lexical = {"min_shared_terms": 1, "answerable_queries_kept": round(kept, 4), "unanswerable_rejected": round(rejected, 4),
                   "youden_j": round(kept + rejected - 1, 4)}
        rule = "cosine_floor" if cosine["youden_j"] >= lexical["youden_j"] else "lexical_overlap"
        out = {"embedder": {"rule": rule, "vector_min_score": cosine["threshold"] if rule == "cosine_floor" else None,
                            "min_shared_terms": 1 if rule == "lexical_overlap" else None,
                            "candidates": {"cosine_floor": cosine, "lexical_overlap": lexical}}}
        if reranker.available:
            rr = _floor_rule(rsec, rbest, rneg, MARGIN["rerank"])
            useful = rr["unanswerable_rejected"] >= 0.5 and rr["relevant_sections_kept"] == 1.0
            out["reranker"] = {"rerank_min_score": rr["threshold"] if useful else None, "stats": rr,
                               "note": None if useful else "Not used: the cross-encoder scores of relevant and off-topic queries overlap."}
        return out
    finally:
        c.vector_store.drop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hashing-only", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    dataset = json.loads(settings.eval_dataset_path.read_text(encoding="utf-8"))
    out_path = settings.retrieval_calibration_path
    out = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "dataset": settings.eval_dataset_path.name,
           "method": __doc__.split("Thresholds measured")[0].strip(), "embedders": {}, "rerankers": {}}

    runs = [(CachedEmbedder(HashingEmbedder(settings.hashing_dim)), NoopReranker())]
    if not args.hashing_only:
        emb, warn = build_embedder("sentence-transformers", settings.embedding_model, settings.embedding_batch_size, 20000, settings.hashing_dim)
        rr, rwarn = build_reranker(True, settings.reranker_model)
        if warn or rwarn:
            print("Real models unavailable; calibrating the hashing embedder only:", *(warn + rwarn))
        else:
            runs.append((emb, rr))
    for embedder, reranker in runs:
        result = calibrate(embedder, reranker, dataset)
        e = result["embedder"]
        out["embedders"][embedder.name] = e
        chosen = e["candidates"][e["rule"]]
        print(f"{embedder.name}: rule={e['rule']} floor={e['vector_min_score']}  answerable kept {chosen['answerable_queries_kept']:.1%}, "
              f"calibration off-topic rejected {chosen['unanswerable_rejected']:.1%}  (J={chosen['youden_j']})")
        if "reranker" in result:
            out["rerankers"][reranker.name] = result["reranker"]
            st = result["reranker"]["stats"]
            print(f"{reranker.name}: floor={result['reranker']['rerank_min_score']}  candidate {st['threshold']} would reject "
                  f"{st['unanswerable_rejected']:.1%} and keep {st['relevant_sections_kept']:.1%} relevant sections")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Written to", out_path)


if __name__ == "__main__":
    main()
