"""Shared fixtures. Default tests are offline: hashing embedder, in-memory Qdrant, a deterministic
fake reranker and mocked LLM transports. Real-model and live-LLM tests are opt-in (see markers)."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import BACKEND_DIR, Settings
from app.container import build_container
from app.main import create_app
from app.retrieval.embeddings import CachedEmbedder, HashingEmbedder
from app.retrieval.text import tokenize

DEMO_UPLOADS = BACKEND_DIR / "data" / "demo_uploads"
PATIENTS_DIR = BACKEND_DIR / "data" / "synthetic" / "patients"


class FakeReranker:
    """Deterministic stand-in for the cross-encoder: scores by shared query terms."""

    name = "fake-overlap-reranker"
    available = True

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(t)))) for t in texts]


def make_settings(tmp_path: Path | None = None, **overrides) -> Settings:
    base = {
        "embedding_backend": "hashing",
        "reranker_enabled": False,
        "log_json": False,
        "log_level": "WARNING",
        "llm_provider": "offline",
        "qdrant_url": None,
        "qdrant_location": ":memory:",
    }
    if tmp_path is not None:
        base["eval_results_dir"] = tmp_path / "eval_results"
    base.update(overrides)
    return Settings(**base)


def offline_embedder() -> CachedEmbedder:
    return CachedEmbedder(HashingEmbedder(384), max_size=5000, batch_size=16)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def container(settings: Settings):
    return build_container(settings, embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False, seed=True)


@pytest.fixture
def empty_container(settings: Settings):
    """Patients registered, no documents ingested."""
    c = build_container(settings, embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False, seed=False)
    import json

    from app.models import PatientInfo

    manifest = json.loads((settings.data_dir / "patients.json").read_text(encoding="utf-8"))
    for entry in manifest["patients"]:
        c.kb.register_patient(PatientInfo(**entry))
    return c


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(make_settings(tmp_path), embedder=offline_embedder(), reranker=FakeReranker(), use_llm_from_settings=False)
    with TestClient(app) as test_client:
        yield test_client


def read_upload(name: str) -> bytes:
    return (DEMO_UPLOADS / name).read_bytes()
