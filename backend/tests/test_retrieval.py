"""Retrieval: BM25, dense vectors in Qdrant, RRF fusion, reranking, patient isolation."""
from __future__ import annotations

import numpy as np
import pytest

from app.models import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import CachedEmbedder, HashingEmbedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.rerank import NoopReranker
from app.retrieval.text import tokenize
from app.retrieval.vector_store import QdrantVectorStore

STRATEGIES = ["bm25", "vector", "hybrid", "hybrid_rerank"]


def mk(cid: str, patient: str, text: str, section: str = "NOTES") -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid.split("#")[0], patient_id=patient, document_type="other", title="Note",
                 section=section, chunk_index=0, text=text)


# ------------------------------------------------------------------ BM25
def test_bm25_ranks_the_matching_chunk_first():
    chunks = [mk("a#c0", "P", "Oncology consultation documents stage II."), mk("b#c0", "P", "Patient wants to prepare questions."),
              mk("c#c0", "P", "Medication reconciliation: lisinopril.")]
    hits = BM25Index(chunks).search("cancer stage", 3)
    assert hits[0][0].chunk_id == "a#c0" and all(score > 0 for _, score in hits)


def test_bm25_plural_stemming_regression():
    """The original prototype missed 'biomarkers' records when the query said 'biomarker'."""
    assert tokenize("Biomarkers results") == tokenize("biomarker result")
    hits = BM25Index([mk("a#c0", "P", "HER2 positive.", section="BIOMARKERS")]).search("biomarker", 5)
    assert [c.chunk_id for c, _ in hits] == ["a#c0"]


def test_bm25_returns_nothing_for_unrelated_or_empty_queries():
    index = BM25Index([mk("a#c0", "P", "Stage II.")])
    assert index.search("unrelated aardvark", 5) == []
    assert index.search("   ", 5) == []
    assert index.search("the of and", 5) == []  # only stopwords
    assert BM25Index([]).search("stage", 5) == []


def test_bm25_ties_break_by_chunk_id():
    chunks = [mk("b#c0", "P", "Stage I documented."), mk("a#c0", "P", "Stage I documented.")]
    assert [c.chunk_id for c, _ in BM25Index(chunks).search("stage", 5)] == ["a#c0", "b#c0"]


# ------------------------------------------------------------------ embeddings
def test_hashing_embedder_is_deterministic_and_normalized():
    emb = HashingEmbedder(64)
    a, b = emb.embed(["stage II breast cancer"]), emb.embed(["stage II breast cancer"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a[0]), 1.0)
    assert np.isclose(np.linalg.norm(emb.embed([""])[0]), 1.0), "empty text still gets a valid vector"


def test_embedding_cache_batches_and_skips_repeats():
    class Counting(HashingEmbedder):
        def __init__(self):
            super().__init__(32)
            self.texts_embedded = 0

        def embed(self, texts):
            self.texts_embedded += len(texts)
            return super().embed(texts)

    inner = Counting()
    cached = CachedEmbedder(inner, max_size=100, batch_size=2)
    first = cached.embed(["a", "b", "c", "a"])
    second = cached.embed(["a", "b", "c"])
    assert inner.texts_embedded == 3, "duplicates within a call and repeats across calls are embedded once"
    assert np.allclose(first[:3], second)
    assert cached.stats()["batches"] == 2  # 3 unique texts in batches of 2
    assert cached.stats()["hits"] >= 3


# ------------------------------------------------------------------ Qdrant
def test_qdrant_filter_keeps_patients_apart():
    emb = HashingEmbedder(64)
    store = QdrantVectorStore("t", 64)
    store.reset()
    chunks = [mk("a#c0", "P1", "stage II breast cancer"), mk("b#c0", "P2", "stage II breast cancer")]
    store.upsert(chunks, emb.embed([c.text for c in chunks]))
    for patient in ("P1", "P2"):
        results = store.search(patient, emb.embed(["stage II breast cancer"])[0], 10)
        assert [(cid, pid) for cid, pid, _ in results] == [(f"{'a' if patient == 'P1' else 'b'}#c0", patient)]
    assert store.count() == 2
    store.drop()


# ------------------------------------------------------------------ fusion
def test_rrf_scores_match_the_formula():
    fused = dict(reciprocal_rank_fusion({"bm25": ["a", "b"], "vector": ["b", "c"]}, k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)
    assert list(dict(reciprocal_rank_fusion({"bm25": ["a", "b"], "vector": ["b", "c"]}, k=60))) == ["b", "a", "c"]


def test_rrf_weights_shift_the_ranking():
    ranks = {"bm25": ["a", "b"], "vector": ["b", "a"]}
    assert reciprocal_rank_fusion(ranks, weights={"bm25": 2.0, "vector": 1.0})[0][0] == "a"
    assert reciprocal_rank_fusion(ranks, weights={"bm25": 1.0, "vector": 2.0})[0][0] == "b"


# ------------------------------------------------------------------ retrieval service
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_each_strategy_finds_the_diagnosis_and_respects_top_k(container, strategy):
    result = container.retrieval.retrieve("ONC-1001", "final diagnosis pathology report", strategy, 3)
    assert result.strategy == strategy and len(result.hits) <= 3
    assert any(h.chunk.section == "FINAL DIAGNOSIS" for h in result.hits)
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))


def test_hybrid_rerank_reports_every_stage(container):
    result = container.retrieval.retrieve("ONC-1002", "EGFR ALK panel pending", "hybrid_rerank", 5)
    assert set(result.stage_rankings) == {"bm25", "vector", "rrf", "rerank"}
    top = result.hits[0]
    assert {"rrf", "rerank"} <= set(top.stages)
    assert {"bm25_ms", "vector_ms", "fusion_ms", "rerank_ms", "total_ms"} <= set(result.timings_ms)
    assert container.reranker.calls >= 1


def test_rerank_limit_caps_cross_encoder_work(container):
    texts_seen = []
    original = container.reranker.score

    def spy(query, texts):
        texts_seen.append(len(texts))
        return original(query, texts)

    container.reranker.score = spy
    container.retrieval.retrieve("ONC-1001", "stage", "hybrid_rerank", 3, rerank_limit=4)
    assert texts_seen == [4]


def test_missing_reranker_falls_back_to_rrf_order(container):
    container.retrieval.reranker = NoopReranker()
    result = container.retrieval.retrieve("ONC-1001", "stage", "hybrid_rerank", 3)
    hybrid = container.retrieval.retrieve("ONC-1001", "stage", "hybrid", 3)
    assert [h.chunk.chunk_id for h in result.hits] == [h.chunk.chunk_id for h in hybrid.hits]
    assert any("Reranker unavailable" in w for w in result.warnings)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    ("patient", "foreign_query"),
    [("ONC-1001", "lung adenocarcinoma EGFR ALK"), ("ONC-1003", "BRCA serous carcinoma ovary"), ("ONC-1006", "pancreatic adenocarcinoma imaging")],
)
def test_no_cross_patient_leakage(container, strategy, patient, foreign_query):
    result = container.retrieval.retrieve(patient, foreign_query, strategy, 20)
    assert all(h.chunk.patient_id == patient for h in result.hits)
    assert result.blocked_cross_patient == 0


def test_vector_results_from_another_patient_are_dropped(container):
    """Defense in depth: even if the vector store misbehaved, foreign chunks never reach the caller."""
    real_search = container.kb.vector_store.search

    def leaky_search(patient_id, vector, k):
        own = real_search(patient_id, vector, k)
        foreign = real_search("ONC-1002", vector, 2)
        return foreign + own

    container.kb.vector_store.search = leaky_search
    result = container.retrieval.retrieve("ONC-1001", "cancer stage", "vector", 10)
    assert result.blocked_cross_patient == 2
    assert all(h.chunk.patient_id == "ONC-1001" for h in result.hits)


def test_unknown_patient_and_blank_query(container):
    with pytest.raises(Exception) as err:
        container.retrieval.retrieve("ONC-0000", "stage", "bm25")
    assert getattr(err.value, "code", "") == "patient_not_found"
    blank = container.retrieval.retrieve("ONC-1001", "   ", "hybrid")
    assert blank.hits == [] and blank.warnings == ["Empty query."]


def test_cross_encoder_score_cache_only_scores_new_pairs():
    import threading
    from collections import OrderedDict

    from app.retrieval.rerank import CrossEncoderReranker

    class FakeModel:
        def __init__(self):
            self.pairs_scored = 0

        def predict(self, pairs, batch_size, show_progress_bar):
            self.pairs_scored += len(pairs)
            return [float(len(t)) for _, t in pairs]

    rr = object.__new__(CrossEncoderReranker)  # skip loading the real model
    rr.name, rr.batch_size, rr.cache_size = "fake", 8, 3
    rr._model, rr._lock, rr._cache, rr.hits, rr.misses = FakeModel(), threading.Lock(), OrderedDict(), 0, 0

    assert rr.score("q", ["aa", "b"]) == [2.0, 1.0]
    assert rr.score("q", ["b", "ccc"]) == [1.0, 3.0]
    assert rr._model.pairs_scored == 3, "the repeated (q, 'b') pair is served from cache"
    assert rr.score("other query", ["b"]) == [1.0] and rr._model.pairs_scored == 4, "cache is per query"
    assert rr.stats() == {"hits": 1, "misses": 4, "size": 3}, "LRU keeps at most cache_size pairs"
    rr.clear()
    assert rr.stats()["size"] == 0
