"""Patient-scoped retrieval with four independently selectable strategies.

bm25          keyword ranking only
vector        dense cosine ranking in Qdrant only
hybrid        Reciprocal Rank Fusion of bm25 and vector candidates
hybrid_rerank hybrid, then the top `rerank_limit` fused candidates re-scored by a cross-encoder

The access check and the patient filter run before any scoring. Vector results are re-checked
against the registry (defense in depth); any chunk from another patient is dropped and counted.
"""
from __future__ import annotations

import time

from ..config import Settings, Strategy
from ..knowledge import KnowledgeBase
from ..logging_setup import get_logger, log_event
from ..models import RankedId, RetrievalHit, RetrievalResult, StageScore
from ..safety import DemoAccessPolicy
from .embeddings import CachedEmbedder
from .fusion import reciprocal_rank_fusion
from .rerank import Reranker

log = get_logger("retrieval")


class RetrievalService:
    def __init__(self, settings: Settings, kb: KnowledgeBase, embedder: CachedEmbedder, reranker: Reranker, access: DemoAccessPolicy):
        self.settings = settings
        self.kb = kb
        self.embedder = embedder
        self.reranker = reranker
        self.access = access

    def retrieve(
        self,
        patient_id: str,
        query: str,
        strategy: Strategy | None = None,
        top_k: int | None = None,
        *,
        candidate_k: int | None = None,
        rerank_limit: int | None = None,
    ) -> RetrievalResult:
        s = self.settings
        strategy = strategy or s.default_strategy
        top_k = top_k or s.top_k
        cand_k = max(candidate_k or s.candidate_k, top_k)
        rerank_limit = rerank_limit or s.rerank_limit
        self.access.authorize(patient_id)

        result = RetrievalResult(
            patient_id=patient_id,
            query=query,
            strategy=strategy,
            top_k=top_k,
            hits=[],
            embedder=self.embedder.name,
            reranker=self.reranker.name if strategy == "hybrid_rerank" else None,
        )
        if not query.strip():
            result.warnings.append("Empty query.")
            return result

        timings: dict[str, float] = {}
        stages: dict[str, dict[str, StageScore]] = {}
        rankings: dict[str, list[RankedId]] = {}

        bm25_ids: list[str] = []
        if strategy in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            for rank, (chunk, score) in enumerate(self.kb.bm25(patient_id).search(query, cand_k), start=1):
                bm25_ids.append(chunk.chunk_id)
                stages.setdefault(chunk.chunk_id, {})["bm25"] = StageScore(rank=rank, score=round(score, 4))
            timings["bm25_ms"] = _ms(t0)
            rankings["bm25"] = [RankedId(chunk_id=c, rank=i, score=stages[c]["bm25"].score or 0.0) for i, c in enumerate(bm25_ids, 1)]

        vector_ids: list[str] = []
        if strategy in ("vector", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            qvec = self.embedder.embed([query])[0]
            timings["embed_query_ms"] = _ms(t0)
            t0 = time.perf_counter()
            for chunk_id, payload_pid, score in self.kb.vector_store.search(patient_id, qvec, cand_k):
                chunk = self.kb.get_chunk(chunk_id)
                if payload_pid != patient_id or chunk is None or chunk.patient_id != patient_id:
                    result.blocked_cross_patient += 1
                    log_event(log, "cross_patient_result_blocked", patient_id=patient_id, chunk_id=chunk_id)
                    continue
                vector_ids.append(chunk_id)
                stages.setdefault(chunk_id, {})["vector"] = StageScore(rank=len(vector_ids), score=round(score, 4))
            timings["vector_ms"] = _ms(t0)
            rankings["vector"] = [RankedId(chunk_id=c, rank=i, score=stages[c]["vector"].score or 0.0) for i, c in enumerate(vector_ids, 1)]

        if strategy == "bm25":
            ordered = [(c, stages[c]["bm25"].score or 0.0) for c in bm25_ids]
        elif strategy == "vector":
            ordered = [(c, stages[c]["vector"].score or 0.0) for c in vector_ids]
        else:
            t0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                {"bm25": bm25_ids, "vector": vector_ids},
                k=s.rrf_k,
                weights={"bm25": s.bm25_weight, "vector": s.vector_weight},
            )
            for rank, (cid, score) in enumerate(fused, start=1):
                stages.setdefault(cid, {})["rrf"] = StageScore(rank=rank, score=round(score, 6))
            timings["fusion_ms"] = _ms(t0)
            rankings["rrf"] = [RankedId(chunk_id=c, rank=i, score=round(sc, 6)) for i, (c, sc) in enumerate(fused, 1)]
            ordered = fused
            if strategy == "hybrid_rerank":
                if self.reranker.available:
                    t0 = time.perf_counter()
                    candidates = [cid for cid, _ in fused[:rerank_limit]]
                    texts = [self.kb.chunks[cid].search_text for cid in candidates]
                    scores = self.reranker.score(query, texts)
                    reranked = sorted(zip(candidates, scores), key=lambda pair: (-pair[1], pair[0]))
                    for rank, (cid, score) in enumerate(reranked, start=1):
                        stages[cid]["rerank"] = StageScore(rank=rank, score=round(score, 4))
                    timings["rerank_ms"] = _ms(t0)
                    rankings["rerank"] = [RankedId(chunk_id=c, rank=i, score=round(sc, 4)) for i, (c, sc) in enumerate(reranked, 1)]
                    ordered = reranked
                else:
                    result.warnings.append("Reranker unavailable: results use RRF order.")

        for rank, (cid, score) in enumerate(ordered[:top_k], start=1):
            result.hits.append(RetrievalHit(rank=rank, score=round(float(score), 6), chunk=self.kb.chunks[cid], stages=stages.get(cid, {})))
        timings["total_ms"] = round(sum(timings.values()), 2)
        result.timings_ms = timings
        result.stage_rankings = rankings
        return result


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
