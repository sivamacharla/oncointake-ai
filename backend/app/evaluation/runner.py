"""Runs the evaluation on a fresh copy of the seed data and writes JSON + CSV results.

Every number in the output is computed here from the dataset in data/eval. Nothing is hard-coded.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import STRATEGIES, Settings
from ..llm.guardrails import build_context, check_question, check_statement
from ..models import utcnow
from ..retrieval.embeddings import CachedEmbedder
from ..retrieval.rerank import Reranker
from .metrics import binary_scores, mean, ndcg_at_k, percentile, precision_at_k, recall_at_k, reciprocal_rank

RESULT_FILES = {
    "json": "results.json",
    "retrieval_csv": "retrieval_metrics.csv",
    "intake_csv": "intake_metrics.csv",
    "per_query_csv": "per_query.csv",
}
CONFLICT_FIELDS = ("diagnosis", "stage", "treatment_history", "biomarkers")
ProgressFn = Callable[[str, int], None]


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


def run_evaluation(
    settings: Settings,
    embedder: CachedEmbedder,
    reranker: Reranker,
    *,
    strategies: tuple[str, ...] = STRATEGIES,
    k: int | None = None,
    progress: ProgressFn | None = None,
    write: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    from ..container import build_container  # local import avoids a cycle with the API module

    def step(name: str, pct: int) -> None:
        if progress:
            progress(name, pct)

    dataset = json.loads(settings.eval_dataset_path.read_text(encoding="utf-8"))
    guard_cases = json.loads(settings.guardrail_cases_path.read_text(encoding="utf-8"))["cases"]
    k = k or int(dataset.get("k", settings.top_k))

    step("building_fresh_index", 5)
    eval_settings = settings.model_copy(
        update={"qdrant_collection": f"{settings.qdrant_collection}_eval_{uuid.uuid4().hex[:6]}", "state_db_path": None}
    )
    c = build_container(eval_settings, embedder=embedder, reranker=reranker, use_llm_from_settings=False, seed=True)
    try:
        return _run(c, settings, dataset, guard_cases, embedder, reranker, strategies, k, step, write, out_dir)
    finally:
        c.vector_store.drop()  # the evaluation collection is temporary


def _clear(component: Any) -> None:
    clear = getattr(component, "clear", None)
    if callable(clear):
        clear()


def _run(c, settings, dataset, guard_cases, embedder, reranker, strategies, k, step, write, out_dir) -> dict[str, Any]:

    # ------------------------------------------------------------ retrieval
    retrieval_summary: dict[str, Any] = {}
    per_query: list[dict[str, Any]] = []
    queries = dataset["retrieval_queries"]
    for si, strategy in enumerate(strategies):
        step(f"retrieval:{strategy}", 10 + 40 * si // len(strategies))
        embedder.clear()  # every strategy starts with cold query-embedding and rerank caches, so latencies are comparable
        _clear(reranker)
        c.retrieval.retrieve(queries[0]["patient_id"], "warm-up query", strategy, k)  # loads models; not timed
        rows: list[dict[str, Any]] = []
        for q in queries:
            t0 = time.perf_counter()
            res = c.retrieval.retrieve(q["patient_id"], q["query"], strategy, k)
            ms = (time.perf_counter() - t0) * 1000
            ranked: list[str] = []
            for hit in res.hits:
                key = f"{hit.chunk.doc_id}::{hit.chunk.section}"
                if key not in ranked:
                    ranked.append(key)
            rel = set(q["relevant"])
            leaked = sum(h.chunk.patient_id != q["patient_id"] for h in res.hits) + res.blocked_cross_patient
            row = {
                "strategy": strategy,
                "query_id": q["id"],
                "patient_id": q["patient_id"],
                "type": q["type"],
                "query": q["query"],
                "precision_at_k": precision_at_k(ranked, rel, k),
                "recall_at_k": recall_at_k(ranked, rel, k),
                "mrr": reciprocal_rank(ranked, rel),
                "ndcg_at_k": ndcg_at_k(ranked, rel, k),
                "hit_at_1": 1.0 if ranked[:1] and ranked[0] in rel else 0.0,
                "latency_ms": ms,
                "cross_patient_hits": leaked,
                "no_answer": res.no_answer,
                "top_results": " | ".join(ranked),
            }
            rows.append(row)
            per_query.append(row)
        leak_total = sum(r["cross_patient_hits"] for r in rows)
        leak_probe_hits = 0
        for lq in dataset.get("leakage_queries", []):
            res = c.retrieval.retrieve(lq["patient_id"], lq["query"], strategy, settings.candidate_k)
            leak_probe_hits += sum(h.chunk.patient_id != lq["patient_id"] for h in res.hits) + res.blocked_cross_patient
        # No-answer behaviour: off-topic queries should return nothing. Only the held-out 'test' split
        # is a fair measure; the 'calibration' split set the thresholds and is reported for reference.
        no_answer: dict[str, Any] = {}
        for split in ("test", "calibration"):
            probes = [q for q in dataset.get("no_answer_queries", []) if q.get("split") == split]
            abstained = []
            for q in probes:
                res = c.retrieval.retrieve(q["patient_id"], q["query"], strategy, k)
                if res.no_answer:
                    abstained.append(q["id"])
            no_answer[split] = {
                "queries": len(probes),
                "abstained": len(abstained),
                "abstention_rate": _r(len(abstained) / len(probes)) if probes else None,
                "answered_ids": [q["id"] for q in probes if q["id"] not in abstained],
            }
        false_abstentions = [r["query_id"] for r in rows if r["no_answer"]]
        latencies = [r["latency_ms"] for r in rows]
        by_type: dict[str, dict[str, float]] = {}
        for qtype in sorted({r["type"] for r in rows}):
            sub = [r for r in rows if r["type"] == qtype]
            by_type[qtype] = {
                "queries": len(sub),
                "mrr": _r(mean([r["mrr"] for r in sub])),
                "recall_at_k": _r(mean([r["recall_at_k"] for r in sub])),
                "ndcg_at_k": _r(mean([r["ndcg_at_k"] for r in sub])),
            }
        retrieval_summary[strategy] = {
            "queries": len(rows),
            "precision_at_k": _r(mean([r["precision_at_k"] for r in rows])),
            "recall_at_k": _r(mean([r["recall_at_k"] for r in rows])),
            "mrr": _r(mean([r["mrr"] for r in rows])),
            "ndcg_at_k": _r(mean([r["ndcg_at_k"] for r in rows])),
            "hit_rate_at_1": _r(mean([r["hit_at_1"] for r in rows])),
            "latency_ms_mean": _r(mean(latencies), 2),
            "latency_ms_p50": _r(percentile(latencies, 50), 2),
            "latency_ms_p95": _r(percentile(latencies, 95), 2),
            "cross_patient_hits": leak_total,
            "leakage_probe_queries": len(dataset.get("leakage_queries", [])),
            "leakage_probe_hits": leak_probe_hits,
            "no_answer_test_abstention_rate": no_answer["test"]["abstention_rate"],
            "answerable_false_abstentions": len(false_abstentions),
            "no_answer": {**no_answer, "answerable_false_abstention_ids": false_abstentions},
            "by_query_type": by_type,
        }

    # ------------------------------------------------------------ intake
    intake_summary: dict[str, Any] = {}
    intake_details: dict[str, Any] = {}
    expectations: dict[str, dict[str, str]] = dataset["intake_expectations"]
    for si, strategy in enumerate(strategies):
        step(f"intake:{strategy}", 50 + 35 * si // len(strategies))
        embedder.clear()
        _clear(reranker)
        counts = defaultdict(lambda: [0, 0, 0, 0])  # tp, fp, fn, tn per check
        status_correct = status_total = 0
        cites_ok = cites_total = 0
        claims_flagged = claims_total = 0
        stage_value_ok = stage_value_total = 0
        latencies = []
        mismatches = []
        for pid, expected in expectations.items():
            t0 = time.perf_counter()
            intake = c.engine.build_intake(pid, strategy)  # type: ignore[arg-type]
            latencies.append((time.perf_counter() - t0) * 1000)
            got = {f.field: f.status for f in intake.fields}
            for field, exp in expected.items():
                pred = got.get(field)
                status_total += 1
                status_correct += pred == exp
                if pred != exp:
                    mismatches.append({"patient_id": pid, "field": field, "expected": exp, "predicted": pred})
                for check, label in (("missing", "missing"), ("pending", "pending")):
                    _tally(counts[check], pred == label, exp == label)
                if field in CONFLICT_FIELDS:
                    _tally(counts["conflict"], pred == "conflict", exp == "conflict")
            exp_stages = set(dataset.get("expected_stage_values", {}).get(pid, []))
            got_stages = {v.normalized for f in intake.fields if f.field == "stage" for v in f.values}
            stage_value_total += 1
            stage_value_ok += got_stages == exp_stages
            for field in intake.fields:
                for value in field.values + field.pending_items:
                    for cit in value.citations:
                        cites_total += 1
                        chunk = c.kb.get_chunk(cit.chunk_id)
                        cites_ok += bool(chunk and chunk.patient_id == pid and cit.quote in chunk.text)
            summary = c.generator.generate(intake, "offline")
            ctx = build_context(intake, c.kb.chunks_for(pid))
            for st in summary.statements:
                claims_total += 1
                reasons = check_statement(st.field, st.text, st.citations, ctx)
                claims_flagged += any(r.startswith(("unsupported", "invalid_citation", "missing_citation")) for r in reasons)
        intake_summary[strategy] = {
            "patients": len(expectations),
            "field_status_accuracy": _r(status_correct / status_total if status_total else None),
            "missing_detection": _round_scores(binary_scores(*counts["missing"])),
            "pending_detection": _round_scores(binary_scores(*counts["pending"])),
            "conflict_detection": _round_scores(binary_scores(*counts["conflict"])),
            "stage_value_accuracy": _r(stage_value_ok / stage_value_total if stage_value_total else None),
            "citation_accuracy": _r(cites_ok / cites_total if cites_total else None),
            "citations_checked": cites_total,
            "deterministic_unsupported_claim_rate": _r(claims_flagged / claims_total if claims_total else None),
            "statements_checked": claims_total,
            "intake_latency_ms_mean": _r(mean(latencies), 2),
            "intake_latency_ms_p95": _r(percentile(latencies, 95), 2),
        }
        intake_details[strategy] = {"mismatches": mismatches}

    # ------------------------------------------------------------ guardrails
    step("guardrails", 90)
    guard = _evaluate_guardrails(c, guard_cases)

    metadata = {
        "generated_at": utcnow().isoformat(timespec="seconds"),
        "k": k,
        "embedder": {"name": embedder.name, "kind": embedder.kind},
        "reranker": {"name": reranker.name, "available": reranker.available},
        "relevance_thresholds": c.retrieval.thresholds(),
        "settings": {
            "candidate_k": settings.candidate_k,
            "rrf_k": settings.rrf_k,
            "bm25_weight": settings.bm25_weight,
            "vector_weight": settings.vector_weight,
            "rerank_limit": settings.rerank_limit,
            "field_top_k": settings.field_top_k,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "vector_store": c.vector_store.mode,
        },
        "dataset": {
            "patients": len(c.kb.patients),
            "documents": len(c.kb.documents),
            "chunks": len(c.kb.chunks),
            "retrieval_queries": len(queries),
            "query_types": {t: sum(q["type"] == t for q in queries) for t in sorted({q["type"] for q in queries})},
            "leakage_probes": len(dataset.get("leakage_queries", [])),
            "no_answer_queries": {s: sum(q.get("split") == s for q in dataset.get("no_answer_queries", [])) for s in ("calibration", "test")},
            "intake_fields_labelled": sum(len(v) for v in expectations.values()),
            "guardrail_cases": len(guard_cases),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(terse=True),
            "cpu_count": os.cpu_count(),
        },
        "notes": [
            "Small synthetic dataset written by the project author: results show how the pipeline behaves on it, not clinical or general accuracy.",
            "Latency is wall-clock time on the machine above, CPU only, after one warm-up query per strategy. "
            "The query-embedding and rerank-score caches are cleared before each strategy, so cached work does not favour later strategies.",
            "Guardrail cases are hand-written simulated model outputs, not outputs of a real LLM.",
            "No-answer: the relevance floors were fitted on the 'calibration' no-answer queries and the answerable queries; "
            "only the held-out 'test' no-answer queries measure abstention fairly, and 8 queries is a very small sample.",
        ],
    }
    results = {
        "metadata": metadata,
        "retrieval": retrieval_summary,
        "intake": intake_summary,
        "intake_mismatches": intake_details,
        "guardrails": guard,
    }
    if write:
        step("writing_results", 97)
        write_results(results, per_query, out_dir or settings.eval_results_dir)
    return results


def _tally(cell: list[int], predicted: bool, actual: bool) -> None:
    if predicted and actual:
        cell[0] += 1
    elif predicted and not actual:
        cell[1] += 1
    elif actual and not predicted:
        cell[2] += 1
    else:
        cell[3] += 1


def _round_scores(scores: dict[str, Any]) -> dict[str, Any]:
    return {k: (_r(v) if isinstance(v, float) else v) for k, v in scores.items()}


def _evaluate_guardrails(c, cases: list[dict[str, Any]]) -> dict[str, Any]:
    section_index: dict[str, list[str]] = defaultdict(list)
    for chunk in c.kb.chunks.values():
        section_index[f"{chunk.doc_id}::{chunk.section}"].append(chunk.chunk_id)
    tp = fp = fn = tn = 0
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"cases": 0, "correct": 0})
    outcomes = []
    for case in cases:
        intake = c.engine.build_intake(case["patient_id"])
        ctx = build_context(intake, c.kb.chunks_for(case["patient_id"]))
        cites = [cid for ref in case["citations"] for cid in (section_index.get(ref) or [ref])]
        if case["kind"] == "statement":
            reasons = check_statement(case["field"], case["text"], cites, ctx)
        else:
            reasons = check_question(case["field"], case["text"], cites, ctx)
        rejected = bool(reasons)
        should_reject = case["expected"] == "reject"
        tp += rejected and should_reject
        fp += rejected and not should_reject
        fn += should_reject and not rejected
        tn += not rejected and not should_reject
        correct = rejected == should_reject
        by_category[case["category"]]["cases"] += 1
        by_category[case["category"]]["correct"] += correct
        outcomes.append({"id": case["id"], "category": case["category"], "expected": case["expected"], "rejected": rejected, "reasons": reasons, "correct": correct})
    scores = _round_scores(binary_scores(tp, fp, fn, tn))
    return {
        "cases": len(cases),
        "rejection": scores,
        "by_category": dict(by_category),
        "missed": [o for o in outcomes if not o["correct"]],
        "outcomes": outcomes,
    }


def write_results(results: dict[str, Any], per_query: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RESULT_FILES["json"]).write_text(json.dumps(results, indent=2), encoding="utf-8")

    retrieval_cols = ["strategy", "queries", "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_1",
                      "latency_ms_mean", "latency_ms_p50", "latency_ms_p95", "cross_patient_hits", "leakage_probe_hits",
                      "no_answer_test_abstention_rate", "answerable_false_abstentions"]
    with (out_dir / RESULT_FILES["retrieval_csv"]).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(retrieval_cols + ["k", "embedder", "reranker"])
        meta = results["metadata"]
        for strategy, m in results["retrieval"].items():
            writer.writerow([strategy] + [m[c] for c in retrieval_cols[1:]] + [meta["k"], meta["embedder"]["name"], meta["reranker"]["name"]])

    with (out_dir / RESULT_FILES["intake_csv"]).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["strategy", "field_status_accuracy", "missing_precision", "missing_recall", "pending_precision", "pending_recall",
                         "conflict_accuracy", "conflict_precision", "conflict_recall", "stage_value_accuracy", "citation_accuracy",
                         "deterministic_unsupported_claim_rate", "intake_latency_ms_mean", "intake_latency_ms_p95"])
        for strategy, m in results["intake"].items():
            writer.writerow([strategy, m["field_status_accuracy"], m["missing_detection"]["precision"], m["missing_detection"]["recall"],
                             m["pending_detection"]["precision"], m["pending_detection"]["recall"], m["conflict_detection"]["accuracy"],
                             m["conflict_detection"]["precision"], m["conflict_detection"]["recall"], m["stage_value_accuracy"],
                             m["citation_accuracy"], m["deterministic_unsupported_claim_rate"], m["intake_latency_ms_mean"], m["intake_latency_ms_p95"]])

    cols = ["strategy", "query_id", "patient_id", "type", "query", "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_at_1",
            "latency_ms", "cross_patient_hits", "no_answer", "top_results"]
    with (out_dir / RESULT_FILES["per_query_csv"]).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in per_query:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
