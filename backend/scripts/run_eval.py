"""Run the RAG evaluation and write results to eval_results/ (JSON + CSV).

Usage (from backend/):
  python scripts/run_eval.py                         # real models (sentence-transformers + cross-encoder)
  python scripts/run_eval.py --embedding-backend hashing --no-reranker --out ../eval_results/offline_hashing
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.evaluation.runner import run_evaluation  # noqa: E402
from app.logging_setup import configure_logging  # noqa: E402
from app.retrieval.embeddings import build_embedder  # noqa: E402
from app.retrieval.rerank import build_reranker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding-backend", choices=["sentence-transformers", "hashing"])
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--k", type=int)
    parser.add_argument("--out", type=Path, help="Output folder (default: eval_results/)")
    args = parser.parse_args()

    overrides = {"log_json": False, "log_level": "WARNING"}
    if args.embedding_backend:
        overrides["embedding_backend"] = args.embedding_backend
    if args.no_reranker:
        overrides["reranker_enabled"] = False
    settings = Settings(**overrides)
    configure_logging(settings.log_level, settings.log_json)
    embedder, warnings = build_embedder(
        settings.embedding_backend, settings.embedding_model, settings.embedding_batch_size, settings.embedding_cache_size, settings.hashing_dim
    )
    reranker, rw = build_reranker(settings.reranker_enabled, settings.reranker_model)
    for w in warnings + rw:
        print("WARNING:", w)

    results = run_evaluation(settings, embedder, reranker, k=args.k, out_dir=args.out,
                             progress=lambda stage, pct: print(f"[{pct:3d}%] {stage}"))
    meta = results["metadata"]
    print(f"\nEmbedder: {meta['embedder']['name']}  Reranker: {meta['reranker']['name']}  k={meta['k']}")
    print(f"{'strategy':14} {'P@k':>6} {'R@k':>6} {'MRR':>6} {'nDCG':>6} {'p50ms':>7} {'p95ms':>7} leak")
    for name, m in results["retrieval"].items():
        print(f"{name:14} {m['precision_at_k']:6.3f} {m['recall_at_k']:6.3f} {m['mrr']:6.3f} {m['ndcg_at_k']:6.3f} "
              f"{m['latency_ms_p50']:7.1f} {m['latency_ms_p95']:7.1f} {m['cross_patient_hits'] + m['leakage_probe_hits']}")
    print(f"\n{'strategy':14} {'status':>7} {'missP':>6} {'missR':>6} {'confAcc':>7} {'cite':>6} {'unsup':>6} {'ms':>7}")
    for name, m in results["intake"].items():
        md = m["missing_detection"]
        print(f"{name:14} {m['field_status_accuracy']:7.3f} {md['precision'] or 0:6.3f} {md['recall'] or 0:6.3f} "
              f"{m['conflict_detection']['accuracy']:7.3f} {m['citation_accuracy']:6.3f} {m['deterministic_unsupported_claim_rate']:6.3f} "
              f"{m['intake_latency_ms_mean']:7.1f}")
    g = results["guardrails"]["rejection"]
    print(f"\nGuardrails: precision={g['precision']} recall={g['recall']} accuracy={g['accuracy']} "
          f"missed={[m['id'] for m in results['guardrails']['missed']]}")
    print("Written to:", (args.out or settings.eval_results_dir).resolve())
    print(json.dumps(results["intake_mismatches"], indent=1)[:1500])


if __name__ == "__main__":
    main()
