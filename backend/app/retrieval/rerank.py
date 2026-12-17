"""Cross-encoder reranking of fused candidates."""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Protocol

from ..logging_setup import get_logger, log_event

log = get_logger("rerank")


class Reranker(Protocol):
    name: str
    available: bool

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class NoopReranker:
    """Used when reranking is disabled or the model cannot load. hybrid_rerank then keeps RRF order."""

    name = "none"
    available = False

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [0.0] * len(texts)


class CrossEncoderReranker:
    """Cross-encoder with an LRU score cache.

    A (query, passage) score never changes, so after an upload only the new document's pairs are
    scored again; the intake refresh re-asks 18 field queries whose other pairs are already cached.
    """

    available = True

    def __init__(self, model_name: str, batch_size: int = 32, cache_size: int = 20000):
        from sentence_transformers import CrossEncoder

        if cache_size < 0:
            raise ValueError("cache_size must be >= 0 (0 disables the cache)")
        self.name = model_name
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._model = CrossEncoder(model_name, device="cpu")
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(query: str, text: str) -> tuple[str, str]:
        return query, hashlib.sha1(text.encode("utf-8")).hexdigest()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        keys = [self._key(query, t) for t in texts]
        with self._lock:
            todo = [i for i, k in enumerate(keys) if k not in self._cache]
            self.hits += len(texts) - len(todo)
            self.misses += len(todo)
            if todo:
                fresh = self._model.predict(
                    [(query, texts[i]) for i in todo], batch_size=self.batch_size, show_progress_bar=False
                )
                for i, s in zip(todo, fresh):
                    self._cache[keys[i]] = float(s)
            out = []
            for k in keys:
                self._cache.move_to_end(k)
                out.append(self._cache[k])
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return out

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "size": len(self._cache)}


def build_reranker(enabled: bool, model_name: str) -> tuple[Reranker, list[str]]:
    if not enabled:
        return NoopReranker(), ["Reranking is disabled (ONCO_RERANKER_ENABLED=false)."]
    try:
        return CrossEncoderReranker(model_name), []
    except Exception as exc:
        log_event(log, "reranker_unavailable", model=model_name, error=str(exc))
        return NoopReranker(), [
            f"Could not load reranker '{model_name}' ({type(exc).__name__}). hybrid_rerank will use RRF order."
        ]
