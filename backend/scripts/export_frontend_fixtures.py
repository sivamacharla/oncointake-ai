"""Writes real API responses (offline embedder, fake-free) to frontend/src/test/fixtures for contract-faithful UI tests.

Run from backend/:  python scripts/export_frontend_fixtures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import REPO_DIR, Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.embeddings import CachedEmbedder, HashingEmbedder  # noqa: E402
from app.retrieval.rerank import NoopReranker  # noqa: E402

OUT = REPO_DIR / "frontend" / "src" / "test" / "fixtures"


def main() -> None:
    settings = Settings(embedding_backend="hashing", reranker_enabled=False, llm_provider="offline", log_level="WARNING")
    app = create_app(settings, embedder=CachedEmbedder(HashingEmbedder(384)), reranker=NoopReranker(), use_llm_from_settings=False)
    OUT.mkdir(parents=True, exist_ok=True)
    with TestClient(app) as c:
        data = {
            "health": c.get("/api/health").json(),
            "config": c.get("/api/config").json(),
            "patients": c.get("/api/patients").json(),
            "documents_1001": c.get("/api/patients/ONC-1001/documents").json(),
            "intake_1001": c.get("/api/patients/ONC-1001/intake?strategy=hybrid").json(),
            "intake_1004": c.get("/api/patients/ONC-1004/intake?strategy=hybrid").json(),
            "summary_1001": c.get("/api/patients/ONC-1001/summary?mode=offline").json(),
            "summary_1001_llm_fallback": c.get("/api/patients/ONC-1001/summary?mode=llm").json(),
            "search_1002": c.post("/api/retrieval/search", json={"patient_id": "ONC-1002", "query": "biomarker panel", "strategy": "hybrid", "top_k": 3}).json(),
            "compare_1001": c.post("/api/retrieval/compare", json={"patient_id": "ONC-1001", "query": "cancer stage", "top_k": 3}).json(),
        }
    data["evaluation"] = json.loads((REPO_DIR / "eval_results" / "results.json").read_text(encoding="utf-8"))
    for name, payload in data.items():
        (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(data)} fixtures to {OUT}")


if __name__ == "__main__":
    main()
