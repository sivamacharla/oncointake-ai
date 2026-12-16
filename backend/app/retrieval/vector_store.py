"""Qdrant vector storage with a mandatory patient filter on every search.

Runs against a Qdrant server (ONCO_QDRANT_URL, used by Docker Compose) or in embedded local mode
(':memory:' or a folder) when no URL is set, so the app and tests also run without Docker.
"""
from __future__ import annotations

import threading
import time
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from ..logging_setup import get_logger
from ..models import Chunk

log = get_logger("vector_store")
_NAMESPACE = uuid.UUID("5b0f3c8e-7a52-4c6f-9d1e-0c4b2a1f6e93")


class QdrantVectorStore:
    def __init__(self, collection: str, dim: int, url: str | None = None, api_key: str | None = None, location: str = ":memory:"):
        self.collection = collection
        self.dim = dim
        if url:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=10)
            self.mode = "server"
            self.target = url
        else:
            self.client = QdrantClient(location=":memory:") if location == ":memory:" else QdrantClient(path=location)
            self.mode = "embedded"
            self.target = location
        self._lock = threading.Lock()

    def wait_until_ready(self, attempts: int = 30, delay_s: float = 1.0) -> None:
        """In Docker Compose the API can start before Qdrant accepts connections; wait a bounded time."""
        if self.mode != "server":
            return
        last: Exception | None = None
        for _ in range(attempts):
            try:
                self.client.get_collections()
                return
            except Exception as exc:  # connection refused, timeout, 503 while starting
                last = exc
                time.sleep(delay_s)
        raise RuntimeError(f"Qdrant at {self.target} did not become reachable: {last}")

    def reset(self) -> None:
        """Recreate the collection. The document registry is in memory, so vectors are rebuilt with it."""
        with self._lock:
            if self.client.collection_exists(self.collection):
                self.client.delete_collection(self.collection)
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            )
            if self.mode == "server":  # keyword index speeds up the patient filter; embedded mode has none
                self.client.create_payload_index(
                    self.collection, field_name="patient_id", field_schema=models.PayloadSchemaType.KEYWORD
                )

    def drop(self) -> None:
        with self._lock:
            if self.client.collection_exists(self.collection):
                self.client.delete_collection(self.collection)

    @staticmethod
    def point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(_NAMESPACE, chunk_id))

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        points = [
            models.PointStruct(
                id=self.point_id(c.chunk_id),
                vector=v.astype(float).tolist(),
                payload={"chunk_id": c.chunk_id, "patient_id": c.patient_id, "doc_id": c.doc_id},
            )
            for c, v in zip(chunks, vectors)
        ]
        if points:
            with self._lock:
                self.client.upsert(self.collection, points=points, wait=True)

    def search(self, patient_id: str, vector: np.ndarray, k: int) -> list[tuple[str, str, float]]:
        """Return (chunk_id, patient_id, cosine score). The filter is applied inside Qdrant."""
        flt = models.Filter(must=[models.FieldCondition(key="patient_id", match=models.MatchValue(value=patient_id))])
        with self._lock:
            result = self.client.query_points(
                self.collection, query=vector.astype(float).tolist(), query_filter=flt, limit=k, with_payload=True
            )
        return [(p.payload["chunk_id"], p.payload["patient_id"], float(p.score)) for p in result.points]

    def count(self) -> int:
        with self._lock:
            return self.client.count(self.collection).count

    def health(self) -> dict[str, object]:
        try:
            with self._lock:
                self.client.get_collections()
            return {"ok": True, "mode": self.mode, "target": self.target, "points": self.count()}
        except Exception as exc:
            return {"ok": False, "mode": self.mode, "target": self.target, "error": str(exc)}
