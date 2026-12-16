"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

score(d) = sum over retrievers r of  weight_r / (k + rank_r(d)),  ranks starting at 1.
RRF uses ranks only, so BM25 scores and cosine similarities never need a common scale.
"""
from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]], k: int = 60, weights: dict[str, float] | None = None
) -> list[tuple[str, float]]:
    weights = weights or {}
    scores: dict[str, float] = defaultdict(float)
    for name, ids in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, item in enumerate(ids, start=1):
            scores[item] += weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
