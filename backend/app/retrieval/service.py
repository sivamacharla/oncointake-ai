"""Patient-scoped retrieval with four independently selectable strategies.

bm25          keyword ranking only
vector        dense cosine ranking in Qdrant only
hybrid        Reciprocal Rank Fusion of bm25 and vector candidates
hybrid_rerank hybrid, then the top `rerank_limit` fused candidates re-scored by a cross-encoder

The access check and the patient filter run before any scoring. Vector results are re-checked
against the registry (defense in depth); any chunk from another patient is dropped and counted.

No-answer handling: dense retrieval always returns its top k, however unrelated the query. Vector
candidates below a calibrated cosine floor, and reranked candidates below a calibrated
cross-encoder floor, are dropped. A query with no candidate left returns no hits and
no_answer=True. The floors are measured per model by scripts/calibrate_retrieval.py on labelled
answerable and unanswerable queries; a model with no calibration gets no floor (and a warning).

Hits are retrieval candidates, not confirmed evidence: the intake engine still has to extract and
verify a value from them.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..config import Settings, Strategy
from ..knowledge import KnowledgeBase
from ..logging_setup import get_logger, log_event
from ..models import RankedId, RetrievalHit, RetrievalResult, StageScore
from ..safety import DemoAccessPolicy
from .embeddings import CachedEmbedder
from .fusion import reciprocal_rank_fusion
from .rerank import Reranker
from .text import tokenize

log = get_logger("retrieval")


class RetrievalService:
    def __init__(self, settings: Settings, kb: KnowledgeBase, embedder: CachedEmbedder, reranker: Reranker, access: DemoAccessPolicy):
        self.settings = settings
        self.kb = kb
        self.embedder = embedder
        self.reranker = reranker
        self.access = access
        self.vector_floor, self.rerank_floor, self.lexical_gate, self.threshold_source = resolve_thresholds(
            settings, embedder.name, reranker.name
        )

    def thresholds(self, strategy: str = "hybrid_rerank") -> dict:
        """The relevance thresholds in force (what a no-answer result was decided against)."""
        return {
            "vector_min_score": self.vector_floor,
            "rerank_min_score": self.rerank_floor if strategy == "hybrid_rerank" else None,
            "vector_rule": "lexical_overlap" if self.lexical_gate else ("cosine_floor" if self.vector_floor is not None else None),
            "source": self.threshold_source,
        }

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
        result.thresholds = self.thresholds(strategy)

        bm25_ids: list[str] = []
        if strategy in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            for rank, (chunk, score) in enumerate(self.kb.bm25(patient_id).search(query, cand_k), start=1):
                bm25_ids.append(chunk.chunk_id)
                stages.setdefault(chunk.chunk_id, {})["bm25"] = StageScore(rank=rank, score=round(score, 4))
            timings["bm25_ms"] = _ms(t0)
            rankings["bm25"] = [RankedId(chunk_id=c, rank=i, score=stages[c]["bm25"].score or 0.0) for i, c in enumerate(bm25_ids, 1)]

        vector_ids: list[str] = []
        gated = False
        if strategy in ("vector", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            qvec = self.embedder.embed([query])[0]
            timings["embed_query_ms"] = _ms(t0)
            t0 = time.perf_counter()
            # Lexical (hashing) embedder: with no word in common, its cosine is noise.
            gated = self.lexical_gate and not any(t in self.kb.bm25(patient_id).df for t in tokenize(query))
            for chunk_id, payload_pid, score in self.kb.vector_store.search(patient_id, qvec, cand_k):
                chunk = self.kb.get_chunk(chunk_id)
                if payload_pid != patient_id or chunk is None or chunk.patient_id != patient_id:
                    result.blocked_cross_patient += 1
                    log_event(log, "cross_patient_result_blocked", patient_id=patient_id, chunk_id=chunk_id)
                    continue
                if gated or (self.vector_floor is not None and score < self.vector_floor):
                    result.below_threshold["vector"] = result.below_threshold.get("vector", 0) + 1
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
                    if self.rerank_floor is not None:
                        kept = [(cid, sc) for cid, sc in reranked if sc >= self.rerank_floor]
                        if len(kept) < len(reranked):
                            result.below_threshold["rerank"] = len(reranked) - len(kept)
                        reranked = kept
                    timings["rerank_ms"] = _ms(t0)
                    rankings["rerank"] = [RankedId(chunk_id=c, rank=i, score=round(sc, 4)) for i, (c, sc) in enumerate(reranked, 1)]
                    ordered = reranked
                else:
                    result.warnings.append("Reranker unavailable: results use RRF order.")

        # Identical text from the same document and section (a footer on each page) is shown once,
        # with every location listed, so repeats do not crowd out other passages.
        by_text: dict[tuple[str, str, str], RetrievalHit] = {}
        for cid, score in ordered:
            chunk = self.kb.chunks[cid]
            key = (chunk.doc_id, chunk.section, chunk.text)
            pages = [p for p in (chunk.page_start, chunk.page_end) if p is not None]
            if key in by_text:
                hit = by_text[key]
                hit.duplicate_chunk_ids.append(cid)
                hit.pages = sorted(set(hit.pages) | set(pages))
                continue
            if len(result.hits) >= top_k:
                continue
            hit = RetrievalHit(rank=len(result.hits) + 1, score=round(float(score), 6), chunk=chunk, stages=stages.get(cid, {}), pages=sorted(set(pages)))
            by_text[key] = hit
            result.hits.append(hit)
        if not result.hits:
            result.no_answer = True
            result.warnings.append("No passage in this patient's records met the relevance threshold for this query.")
            if gated:  # say why: a reworded question is not the same as a missing answer
                result.warnings.append(
                    "The query shares no word with this patient's records. The offline hashing embedder matches "
                    "words, not meaning, so a reworded question can miss a passage that answers it; try the "
                    "wording used in the records or a semantic embedding model."
                )
        timings["total_ms"] = round(sum(timings.values()), 2)
        result.timings_ms = timings
        result.stage_rankings = rankings
        return result


def load_calibration(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def resolve_thresholds(settings: Settings, embedder_name: str, reranker_name: str) -> tuple[float | None, float | None, bool, str]:
    """Pick the no-answer rules: explicit settings win, then the calibration file, else none.

    Returns (vector floor, rerank floor, lexical gate, source).
    """
    if not settings.relevance_thresholds_enabled:
        return None, None, False, "disabled"
    calibration = load_calibration(settings.retrieval_calibration_path)
    emb = calibration.get("embedders", {}).get(embedder_name, {})
    vector, rerank, lexical = settings.vector_min_score, settings.rerank_min_score, False
    source = "settings" if vector is not None or rerank is not None else "none"
    if vector is None:
        vector = emb.get("vector_min_score")
        lexical = emb.get("rule") == "lexical_overlap"
    if rerank is None:
        rerank = calibration.get("rerankers", {}).get(reranker_name, {}).get("rerank_min_score")
    if source == "none" and (vector is not None or rerank is not None or lexical):
        source = "calibration"
    if vector is None and not lexical:
        log_event(log, "relevance_floor_missing", embedder=embedder_name,
                  message="No calibrated no-answer rule for this embedder: dense retrieval cannot abstain.")
    return vector, rerank, lexical, source


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
