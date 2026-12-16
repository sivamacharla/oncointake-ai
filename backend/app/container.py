"""Builds and wires every service once. Tests inject offline embedders, fake rerankers and mock LLMs."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .config import Settings
from .ingestion.service import IngestionService, seed_from_directory
from .jobs import JobStore
from .knowledge import KnowledgeBase
from .llm.generator import SummaryGenerator
from .llm.providers import LLMProvider, OpenAICompatibleProvider
from .logging_setup import get_logger, log_event
from .onboarding.engine import OnboardingEngine
from .retrieval.embeddings import CachedEmbedder, build_embedder
from .retrieval.rerank import Reranker, build_reranker
from .retrieval.service import RetrievalService
from .retrieval.vector_store import QdrantVectorStore
from .safety import DemoAccessPolicy

log = get_logger("container")


@dataclass
class Container:
    settings: Settings
    embedder: CachedEmbedder
    reranker: Reranker
    vector_store: QdrantVectorStore
    kb: KnowledgeBase
    access: DemoAccessPolicy
    ingestion: IngestionService
    retrieval: RetrievalService
    engine: OnboardingEngine
    generator: SummaryGenerator
    jobs: JobStore
    warnings: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    evaluation_lock: threading.Lock = field(default_factory=threading.Lock)


def build_llm_provider(settings: Settings) -> LLMProvider | None:
    if not settings.llm_configured:
        return None
    return OpenAICompatibleProvider(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value() if settings.llm_api_key else None,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        backoff=settings.llm_backoff_seconds,
    )


def build_container(
    settings: Settings,
    *,
    embedder: CachedEmbedder | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
    use_llm_from_settings: bool = True,
    seed: bool | None = None,
) -> Container:
    warnings: list[str] = []
    if embedder is None:
        embedder, w = build_embedder(
            settings.embedding_backend,
            settings.embedding_model,
            settings.embedding_batch_size,
            settings.embedding_cache_size,
            settings.hashing_dim,
        )
        warnings += w
    if reranker is None:
        reranker, w = build_reranker(settings.reranker_enabled, settings.reranker_model)
        warnings += w
    if llm_provider is None and use_llm_from_settings:
        llm_provider = build_llm_provider(settings)

    vector_store = QdrantVectorStore(
        settings.qdrant_collection,
        embedder.dim,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        location=settings.qdrant_location,
    )
    vector_store.wait_until_ready()
    kb = KnowledgeBase(embedder, vector_store, settings.bm25_k1, settings.bm25_b)
    access = DemoAccessPolicy(kb.patient_ids)
    ingestion = IngestionService(settings, kb)
    retrieval = RetrievalService(settings, kb, embedder, reranker, access)
    engine = OnboardingEngine(settings, kb, retrieval)
    generator = SummaryGenerator(settings, kb, llm_provider)
    container = Container(
        settings=settings,
        embedder=embedder,
        reranker=reranker,
        vector_store=vector_store,
        kb=kb,
        access=access,
        ingestion=ingestion,
        retrieval=retrieval,
        engine=engine,
        generator=generator,
        jobs=JobStore(),
        warnings=warnings,
    )
    if seed if seed is not None else settings.seed_on_startup:
        started = time.perf_counter()
        report = seed_from_directory(kb, ingestion, settings.data_dir)
        log_event(
            log,
            "seeded",
            documents=sum(r["status"] == "ingested" for r in report),
            skipped=sum(r["status"] != "ingested" for r in report),
            ms=round((time.perf_counter() - started) * 1000, 1),
            embedder=embedder.name,
            reranker=reranker.name,
            vector_store=vector_store.mode,
        )
    if reranker.available and settings.warm_up_models:
        # The first cross-encoder call pays a one-off warm-up (about 3 s on CPU); pay it at startup, not on a user's request.
        started = time.perf_counter()
        reranker.score("warm-up query", ["warm-up passage"])
        log_event(log, "reranker_warmed", ms=round((time.perf_counter() - started) * 1000, 1))
    return container
