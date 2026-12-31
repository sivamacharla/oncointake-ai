# syntax=docker/dockerfile:1.7
# The public demo: the API and the web app, without PyTorch in ONE container, small enough for a free host.
# This is not the full setup (docker-compose.yml is). Nothing is stored: a restart starts fresh.
#   docker build -f demo/Dockerfile -t oncointake-demo .
#   docker run --rm -p 8080:8080 --memory 512m oncointake-demo
FROM node:24-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN VITE_PUBLIC_DEMO=true npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends nginx-light tini
WORKDIR /app
COPY backend/requirements.txt ./
RUN pip install -r requirements.txt
COPY backend/app ./app
COPY backend/data ./data
COPY eval_results ./eval_results
COPY --from=web /web/dist ./web
COPY demo/nginx.conf.template demo/start.sh ./demo/
RUN python -m compileall -q /app && useradd --create-home --uid 10001 appuser
USER appuser
ENV PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=60s --timeout=5s --start-period=180s --retries=4 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/api/health')" || exit 1
ENTRYPOINT ["tini", "-g", "--", "bash", "/app/demo/start.sh"]
