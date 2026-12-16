"""Opt-in LIVE tests. Skipped by default; everything else in the suite is offline and mocked.

  ONCO_RUN_MODEL_TESTS=1  loads the real sentence-transformers embedder and cross-encoder
                          (downloads them on first run).
  ONCO_RUN_LIVE_LLM=1     calls the OpenAI-compatible endpoint configured by ONCO_LLM_* settings
                          (incurs API cost).
"""
from __future__ import annotations

import os

import pytest

from app.config import Settings
from app.container import build_container
from app.llm.guardrails import build_context, check_question, check_statement
from tests.conftest import make_settings


@pytest.fixture(scope="module")
def real_models():
    if os.getenv("ONCO_RUN_MODEL_TESTS") != "1":
        pytest.skip("set ONCO_RUN_MODEL_TESTS=1 to load the real models")
    from app.retrieval.embeddings import build_embedder
    from app.retrieval.rerank import build_reranker

    s = Settings()
    embedder, warnings = build_embedder("sentence-transformers", s.embedding_model, 32, 5000, 384)
    assert not warnings, warnings
    reranker, rw = build_reranker(True, s.reranker_model)
    assert not rw, rw
    return embedder, reranker


@pytest.mark.models
def test_semantic_retrieval_finds_paraphrased_diagnosis(real_models, tmp_path):
    embedder, reranker = real_models
    c = build_container(make_settings(tmp_path), embedder=embedder, reranker=reranker, use_llm_from_settings=False, seed=True)
    result = c.retrieval.retrieve("ONC-1002", "what kind of tumor was found in the chest", "vector", 3)
    assert any(h.chunk.section in ("FINAL DIAGNOSIS", "ASSESSMENT") for h in result.hits)


@pytest.mark.models
def test_cross_encoder_prefers_the_relevant_passage(real_models):
    _, reranker = real_models
    good, bad = reranker.score("cancer stage", ["Oncology consultation documents stage II.", "Patient prefers email contact."])
    assert good > bad


@pytest.mark.live_llm
def test_live_llm_summary_passes_guardrails(tmp_path):
    if os.getenv("ONCO_RUN_LIVE_LLM") != "1":
        pytest.skip("set ONCO_RUN_LIVE_LLM=1 and ONCO_LLM_PROVIDER/ONCO_LLM_MODEL/ONCO_LLM_API_KEY to call a real LLM")
    live = Settings()
    if not live.llm_configured:
        pytest.skip("ONCO_LLM_PROVIDER=openai_compatible and ONCO_LLM_MODEL are required")
    s = make_settings(tmp_path, llm_provider="openai_compatible", llm_model=live.llm_model, llm_base_url=live.llm_base_url, llm_api_key=live.llm_api_key)
    from tests.conftest import FakeReranker, offline_embedder

    c = build_container(s, embedder=offline_embedder(), reranker=FakeReranker(), seed=True)
    intake = c.engine.build_intake("ONC-1004")
    summary = c.generator.generate(intake, "llm")
    assert summary.generation_mode in ("llm", "deterministic_fallback")
    ctx = build_context(intake, c.kb.chunks_for("ONC-1004"))
    for st in summary.statements:
        if st.origin == "llm":
            assert check_statement(st.field, st.text, st.citations, ctx) == []
    for q in summary.follow_up_questions:
        if q.origin == "llm":
            assert check_question(q.field, q.question, q.citations, ctx) == []
