#!/usr/bin/env bash
# Starts the demo and stops the container as soon as one part ends, so that the host replaces it.
set -euo pipefail
cd /app
printf '{"name":"oncointake-ai","commit":"%s","startedAt":"%s","model":"none (rules and quotes)","data":"synthetic"}\n' \
  "${RENDER_GIT_COMMIT:-${COMMIT_SHA:-local}}" "$(date -u +%FT%TZ)" > /tmp/version.json
sed "s/__PORT__/$PORT/" demo/nginx.conf.template > /tmp/nginx.conf

# The sentence-transformer and cross-encoder models need more memory than a free host has. The demo
# uses the project's built-in hashing embedder and no reranker, and says so in /api/health.
export ONCO_ENVIRONMENT=public-demo ONCO_EMBEDDING_BACKEND=hashing ONCO_RERANKER_ENABLED=false \
  ONCO_DEFAULT_STRATEGY=hybrid ONCO_LLM_PROVIDER=offline ONCO_EVAL_RESULTS_DIR=/app/eval_results ONCO_LOG_LEVEL=WARNING
uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8010 --no-access-log &
api8010=$!
# The port opens last, when the API can answer, so nobody sees a page that cannot load its data.
wait_for() { until (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; do kill -0 "$2" || exit 1; sleep 2; done; }
wait_for 8010 "$api8010"
nginx -c /tmp/nginx.conf -g 'daemon off;' &
wait -n
