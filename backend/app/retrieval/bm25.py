"""Okapi BM25 over one patient's chunks.

One index is built per patient, so scoring never sees another patient's records (the patient
filter is applied before scoring, as in the original prototype).
"""
from __future__ import annotations

import math
from collections import Counter

from ..models import Chunk
from .text import tokenize


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        docs = [tokenize(c.search_text) for c in self.chunks]
        self.tf = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.df = Counter(t for d in docs for t in set(d))
        self.n = len(self.chunks)

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        terms = set(tokenize(query))
        if not terms or not self.chunks or k <= 0:
            return []
        scored: list[tuple[Chunk, float]] = []
        for chunk, tf, length in zip(self.chunks, self.tf, self.lengths):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                norm = freq + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                score += self.idf(term) * freq * (self.k1 + 1) / norm
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:k]
