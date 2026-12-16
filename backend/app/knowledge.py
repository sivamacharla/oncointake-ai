"""In-memory registry of patients, documents and chunks, kept in step with the BM25 and Qdrant indexes."""
from __future__ import annotations

import threading
from collections import defaultdict

import numpy as np

from .errors import IngestionError
from .models import Chunk, Correction, DocumentRecord, PatientInfo
from .retrieval.bm25 import BM25Index
from .retrieval.embeddings import CachedEmbedder
from .retrieval.vector_store import QdrantVectorStore


class KnowledgeBase:
    def __init__(self, embedder: CachedEmbedder, vector_store: QdrantVectorStore, bm25_k1: float = 1.5, bm25_b: float = 0.75):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self._lock = threading.RLock()
        self.patients: dict[str, PatientInfo] = {}
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: dict[str, Chunk] = {}
        self._patient_docs: dict[str, list[str]] = defaultdict(list)
        self._patient_chunks: dict[str, list[str]] = defaultdict(list)
        self._bm25: dict[str, BM25Index] = {}
        self._fingerprints: dict[tuple[str, str], str] = {}
        self._reserved_ids: set[str] = set()
        self.corrections: dict[str, dict[str, Correction]] = defaultdict(dict)
        self.version = 0
        self.seed_report: list[dict[str, str]] = []
        vector_store.reset()

    # ------------------------------------------------------------ patients
    def register_patient(self, info: PatientInfo) -> None:
        with self._lock:
            self.patients[info.patient_id] = info

    def patient_ids(self) -> set[str]:
        with self._lock:
            return set(self.patients)

    def has_patient(self, patient_id: str) -> bool:
        with self._lock:
            return patient_id in self.patients

    # ------------------------------------------------------------ documents
    def find_duplicate(self, patient_id: str, fingerprint: str) -> str | None:
        with self._lock:
            return self._fingerprints.get((patient_id, fingerprint))

    def reserve_doc_id(self, patient_id: str, filename: str) -> str:
        """Pick a doc id like 'ONC-1001/report.pdf', adding '-2', '-3'... if the name is taken."""
        with self._lock:
            base = f"{patient_id}/{filename}"
            candidate, n = base, 2
            while candidate in self.documents or candidate in self._reserved_ids:
                stem, dot, ext = filename.rpartition(".")
                candidate = f"{patient_id}/{stem}-{n}.{ext}" if dot else f"{base}-{n}"
                n += 1
            self._reserved_ids.add(candidate)
            return candidate

    def release_doc_id(self, doc_id: str) -> None:
        with self._lock:
            self._reserved_ids.discard(doc_id)

    def add_document(self, record: DocumentRecord, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self._lock:
            existing = self._fingerprints.get((record.patient_id, record.content_hash))
            if existing:  # re-checked under the lock: concurrent uploads of one file ingest it once
                self._reserved_ids.discard(record.doc_id)
                raise IngestionError(
                    409, "duplicate_document", "This document is already on file for the patient.", {"duplicate_of": existing}
                )
            self.vector_store.upsert(chunks, vectors)
            self.documents[record.doc_id] = record
            self._patient_docs[record.patient_id].append(record.doc_id)
            for chunk in chunks:
                self.chunks[chunk.chunk_id] = chunk
                self._patient_chunks[record.patient_id].append(chunk.chunk_id)
            self._fingerprints[(record.patient_id, record.content_hash)] = record.doc_id
            self._reserved_ids.discard(record.doc_id)
            self._bm25[record.patient_id] = BM25Index(self.chunks_for(record.patient_id), self.bm25_k1, self.bm25_b)
            self.version += 1

    def documents_for(self, patient_id: str) -> list[DocumentRecord]:
        with self._lock:
            return [self.documents[d] for d in self._patient_docs.get(patient_id, [])]

    def chunks_for(self, patient_id: str) -> list[Chunk]:
        with self._lock:
            return [self.chunks[c] for c in self._patient_chunks.get(patient_id, [])]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with self._lock:
            return self.chunks.get(chunk_id)

    def bm25(self, patient_id: str) -> BM25Index:
        with self._lock:
            index = self._bm25.get(patient_id)
            if index is None:
                index = BM25Index([], self.bm25_k1, self.bm25_b)
            return index

    # ------------------------------------------------------------ corrections
    def set_correction(self, patient_id: str, correction: Correction) -> None:
        with self._lock:
            self.corrections[patient_id][correction.field] = correction
            self.version += 1

    def remove_correction(self, patient_id: str, field: str) -> bool:
        with self._lock:
            removed = self.corrections[patient_id].pop(field, None) is not None
            if removed:
                self.version += 1
            return removed

    def corrections_for(self, patient_id: str) -> dict[str, Correction]:
        with self._lock:
            return dict(self.corrections.get(patient_id, {}))

    # ------------------------------------------------------------ stats
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "patients": len(self.patients),
                "documents": len(self.documents),
                "chunks": len(self.chunks),
                "flagged_chunks": sum(1 for c in self.chunks.values() if c.flags),
                "version": self.version,
            }
