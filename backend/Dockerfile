# syntax=docker/dockerfile:1
# Build context: the repository root (see docker-compose.yml), so the committed evaluation
# results can ship with the image and the dashboard has numbers on first start.
#
# INSTALL_ML=true  (default) CPU PyTorch + sentence-transformers; both models are downloaded at
#                  build time so the container never needs network access at runtime.
# INSTALL_ML=false small image: hashing embedder, no reranker (labelled as such in /api/health).
FROM python:3.12-slim

ARG INSTALL_ML=true
ARG EMBEDDING_BACKEND=sentence-transformers
ARG RERANKER_ENABLED=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf

WORKDIR /app

COPY backend/requirements.txt backend/requirements-ml.txt ./
RUN pip install -r requirements.txt \
 && if [ "$INSTALL_ML" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch \
      && pip install -r requirements-ml.txt \
      && python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"; \
    fi

COPY backend/app ./app
COPY backend/data ./data
COPY backend/scripts ./scripts
COPY eval_results ./eval_results

RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/state && chown -R appuser /app/eval_results /app/state
USER appuser

ENV ONCO_ENVIRONMENT=container \
    ONCO_EVAL_RESULTS_DIR=/app/eval_results \
    ONCO_EMBEDDING_BACKEND=${EMBEDDING_BACKEND} \
    ONCO_RERANKER_ENABLED=${RERANKER_ENABLED} \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8010
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8010/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8010", "--proxy-headers"]
