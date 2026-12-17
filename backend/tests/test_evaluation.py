"""Evaluation metrics (hand-computed cases) and an end-to-end evaluation run (offline embedder)."""
from __future__ import annotations

import csv
import json
import math

import pytest

from app.evaluation.metrics import binary_scores, ndcg_at_k, percentile, precision_at_k, recall_at_k, reciprocal_rank
from app.evaluation.runner import RESULT_FILES, run_evaluation
from tests.conftest import FakeReranker, offline_embedder


def test_ranking_metrics_by_hand():
    ranked, relevant = ["x", "a", "y", "b", "z"], {"a", "b"}
    assert precision_at_k(ranked, relevant, 5) == pytest.approx(2 / 5)
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 2)
    assert reciprocal_rank(ranked, relevant) == pytest.approx(1 / 2)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranked, relevant, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b"], relevant, 5) == pytest.approx(1.0)
    assert reciprocal_rank(["x"], relevant) == 0.0 and recall_at_k([], set(), 5) == 0.0


def test_classification_scores_and_percentiles():
    s = binary_scores(tp=3, fp=1, fn=1, tn=5)
    assert (s["precision"], s["recall"], s["accuracy"]) == (0.75, 0.75, 0.8)
    assert binary_scores(0, 0, 0, 4)["precision"] is None
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5


def test_full_evaluation_run_writes_json_and_csv(settings, tmp_path):
    out = tmp_path / "results"
    results = run_evaluation(settings, offline_embedder(), FakeReranker(), out_dir=out)
    assert results["metadata"]["dataset"]["retrieval_queries"] == 41
    for strategy, m in results["retrieval"].items():
        assert m["cross_patient_hits"] == 0 and m["leakage_probe_hits"] == 0, strategy
        for key in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"):
            assert 0.0 <= m[key] <= 1.0
    for m in results["intake"].values():
        assert m["citation_accuracy"] == 1.0
        assert m["deterministic_unsupported_claim_rate"] == 0.0
    assert results["guardrails"]["cases"] == 29
    # Misses must be reported, not hidden. (This used to assert that h01-h03 were missed: the old
    # term-only checker could not catch them. The evidence-coverage check added after the
    # independent QA review now rejects them, so the invariant is stated directly instead.)
    guard = results["guardrails"]
    assert [o["id"] for o in guard["missed"]] == [o["id"] for o in guard["outcomes"] if not o["correct"]], "known limits must be reported, not hidden"
    assert {o["id"] for o in guard["outcomes"]} >= {"h01", "h02", "h03"}

    saved = json.loads((out / RESULT_FILES["json"]).read_text(encoding="utf-8"))
    assert saved["retrieval"] == results["retrieval"]
    with (out / RESULT_FILES["per_query_csv"]).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 41 * 4
    with (out / RESULT_FILES["intake_csv"]).open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 4
