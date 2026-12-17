"""Ranking and classification metrics (binary relevance).

Ranked lists are de-duplicated before scoring (an id counts once, at its first rank), so no metric
can exceed 1 when a system returns the same item twice. k must be at least 1.
"""
from __future__ import annotations

import math


def _ranked(ranked: list[str], k: int | None = None) -> list[str]:
    if k is not None and k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    unique = list(dict.fromkeys(ranked))
    return unique if k is None else unique[:k]


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for r in _ranked(ranked, k) if r in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = _ranked(ranked, k)
    if not relevant:
        return 0.0
    return len(set(top) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(_ranked(ranked), start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = _ranked(ranked, k)
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(top) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank-with-interpolation percentile (pct in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def binary_scores(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    total = tp + fp + fn + tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total if total else None,
    }
