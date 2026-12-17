"""Embedding backends with an LRU cache and batching.

- SentenceTransformerEmbedder: real semantic embeddings (default: all-MiniLM-L6-v2, 384-d).
- HashingEmbedder: deterministic feature hashing. Offline and dependency-free, but LEXICAL, not
  semantic. It is used in CI and tests so they need no model download; evaluation results always
  record which embedder produced them.
"""
from __future__ import annotations

import hashlib
import threading
import zlib
from collections import OrderedDict
from typing import Protocol

import numpy as np

from ..logging_setup import get_logger, log_event
from .text import tokenize

log = get_logger("embeddings")


class Embedder(Protocol):
    name: str
    kind: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    kind = "hashing (lexical, offline)"

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[tuple[str, float]]:
        tokens = tokenize(text)
        feats = [(t, 1.0) for t in tokens]
        feats += [(f"{a}_{b}", 0.5) for a, b in zip(tokens, tokens[1:])]
        for t in tokens:  # character trigrams give partial credit for related word forms
            padded = f"#{t}#"
            feats += [(padded[i : i + 3], 0.25) for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, weight in self._features(text):
                h = zlib.crc32(feat.encode("utf-8"))
                out[row, h % self.dim] += weight if (h >> 16) & 1 else -weight
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
            else:
                out[row, 0] = 1.0  # cosine needs a non-zero vector
        return out


class SentenceTransformerEmbedder:
    kind = "sentence-transformers (semantic)"

    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # heavy import, done lazily

        self.name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device="cpu")
        getter = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(getter())
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            vectors = self._model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(vectors, dtype=np.float32)


class CachedEmbedder:
    """LRU cache in front of any embedder. Only texts not already cached are embedded, in batches.

    max_size is the maximum number of cached vectors; 0 disables caching (every text is embedded).
    """

    def __init__(self, inner: Embedder, max_size: int = 20_000, batch_size: int = 32):
        if max_size < 0:
            raise ValueError("max_size must be >= 0 (0 disables the cache)")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.inner = inner
        self.name = inner.name
        self.kind = inner.kind
        self.dim = inner.dim
        self.max_size = max_size
        self.batch_size = batch_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.batches = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.max_size == 0:  # cache disabled: embed unique texts in batches, store nothing
            unique = list(dict.fromkeys(texts))
            vectors: dict[str, np.ndarray] = {}
            for start in range(0, len(unique), self.batch_size):
                batch = unique[start : start + self.batch_size]
                self.batches += 1
                vectors.update(zip(batch, self.inner.embed(batch)))
            with self._lock:
                self.misses += len(texts)
            return np.stack([vectors[t] for t in texts])
        keys = [self._key(t) for t in texts]
        missing: dict[str, str] = {}
        with self._lock:
            for key, text in zip(keys, texts):
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self.hits += 1
                elif key not in missing:
                    missing[key] = text
                    self.misses += 1
        if missing:
            items = list(missing.items())
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                vectors = self.inner.embed([text for _, text in batch])
                self.batches += 1
                with self._lock:
                    for (key, _), vec in zip(batch, vectors):
                        self._cache[key] = vec
                        while len(self._cache) > self.max_size:
                            self._cache.popitem(last=False)
        with self._lock:
            fresh = {k: v for k, v in ((k, self._cache.get(k)) for k in keys) if v is not None}
        if len(fresh) < len(set(keys)):  # cache smaller than the request; embed the rest directly
            rest = [t for k, t in zip(keys, texts) if k not in fresh]
            for k, v in zip([k for k in keys if k not in fresh], self.inner.embed(rest)):
                fresh[k] = v
        return np.stack([fresh[k] for k in keys]) if keys else np.zeros((0, self.dim), dtype=np.float32)

    def clear(self) -> None:
        """Drop cached vectors (stored chunk vectors in Qdrant are unaffected). Used for fair latency runs."""
        with self._lock:
            self._cache.clear()

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "batches": self.batches,
                "size": len(self._cache),
                "max_size": self.max_size,
                "enabled": self.max_size > 0,
            }


def build_embedder(backend: str, model_name: str, batch_size: int, cache_size: int, hashing_dim: int) -> tuple[CachedEmbedder, list[str]]:
    warnings: list[str] = []
    inner: Embedder
    if backend == "sentence-transformers":
        try:
            inner = SentenceTransformerEmbedder(model_name, batch_size)
        except Exception as exc:  # missing package, no network, bad model name
            warnings.append(
                f"Could not load embedding model '{model_name}' ({type(exc).__name__}: {exc}). "
                "Falling back to the offline hashing embedder, which is lexical, not semantic."
            )
            log_event(log, "embedder_fallback", model=model_name, error=str(exc))
            inner = HashingEmbedder(hashing_dim)
    else:
        inner = HashingEmbedder(hashing_dim)
    return CachedEmbedder(inner, cache_size, batch_size), warnings
