"""Environment-based configuration. Every setting can be overridden with an ONCO_* variable."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent

Strategy = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]
STRATEGIES: tuple[Strategy, ...] = ("bm25", "vector", "hybrid", "hybrid_rerank")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ONCO_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- service ---
    environment: str = "development"
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = ["http://localhost:5180", "http://127.0.0.1:5180"]

    # --- data ---
    data_dir: Path = BACKEND_DIR / "data" / "synthetic"
    eval_dataset_path: Path = BACKEND_DIR / "data" / "eval" / "eval_dataset.json"
    guardrail_cases_path: Path = BACKEND_DIR / "data" / "eval" / "guardrail_cases.json"
    eval_results_dir: Path = REPO_DIR / "eval_results"
    seed_on_startup: bool = True
    # Optional SQLite file for uploads, corrections and job records (see app/persistence.py).
    # Unset = everything beyond the synthetic seed data is lost on restart.
    state_db_path: Path | None = None
    warm_up_models: bool = True  # run one throwaway reranker call at startup

    # --- ingestion ---
    chunk_size: int = Field(800, ge=200, le=8000, description="Max characters per chunk")
    chunk_overlap: int = Field(120, ge=0, le=2000, description="Characters carried into the next chunk")
    max_upload_bytes: int = Field(5_000_000, ge=1_000)
    max_document_chars: int = Field(300_000, ge=1_000)
    max_pdf_pages: int = Field(200, ge=1)

    # --- embeddings ---
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(32, ge=1, le=512)
    embedding_cache_size: int = Field(20_000, ge=0)
    hashing_dim: int = Field(384, ge=16, le=4096)

    # --- vector store (Qdrant) ---
    qdrant_url: str | None = None  # e.g. http://qdrant:6333. Unset = embedded local mode.
    qdrant_api_key: SecretStr | None = None
    qdrant_location: str = ":memory:"  # embedded mode: ":memory:" or a folder path
    qdrant_collection: str = "oncointake_chunks"

    # --- retrieval ---
    default_strategy: Strategy = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=200, description="Candidates taken from each retriever")
    rrf_k: int = Field(60, ge=1, description="Reciprocal Rank Fusion constant")
    bm25_weight: float = Field(1.0, ge=0)
    vector_weight: float = Field(1.0, ge=0)
    bm25_k1: float = Field(1.5, ge=0)
    bm25_b: float = Field(0.75, ge=0, le=1)
    # No-answer handling: dense and reranker scores below a calibrated floor are dropped, and a query
    # with nothing left returns no hits. Floors come from retrieval_calibration.json (written by
    # scripts/calibrate_retrieval.py) for the active embedder/reranker; the two settings override it.
    relevance_thresholds_enabled: bool = True
    retrieval_calibration_path: Path = BACKEND_DIR / "data" / "eval" / "retrieval_calibration.json"
    vector_min_score: float | None = Field(None, ge=-1, le=1)
    rerank_min_score: float | None = None

    # --- reranking ---
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_limit: int = Field(20, ge=1, le=200, description="Max fused candidates sent to the cross-encoder")

    # --- onboarding ---
    field_top_k: int = Field(4, ge=1, le=50, description="Chunks kept per field query")

    # --- LLM ---
    llm_provider: Literal["offline", "openai_compatible"] = "offline"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr | None = None
    llm_model: str = ""
    llm_timeout_seconds: float = Field(20.0, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=6)
    llm_backoff_seconds: float = Field(1.0, ge=0)
    llm_max_context_chunks: int = Field(24, ge=1, le=200)
    llm_cache_size: int = Field(256, ge=0)

    @model_validator(mode="after")
    def _check_ranges(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.bm25_weight == 0 and self.vector_weight == 0:
            raise ValueError("at least one of bm25_weight and vector_weight must be greater than 0")
        return self

    @property
    def llm_configured(self) -> bool:
        """An OpenAI-compatible endpoint is selected and a model is named.

        A key is optional so local OpenAI-compatible servers (vLLM, Ollama, LM Studio) work.
        """
        return self.llm_provider == "openai_compatible" and bool(self.llm_model.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
