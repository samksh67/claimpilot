# ClaimPilot — one image, two entry points.
#
#   docker build -t claimpilot .
#   docker run -p 7860:7860 -e ANTHROPIC_API_KEY=sk-ant-… claimpilot           # Streamlit
#   docker run -p 8000:8000 -e PORT=8000 -e APP_MODE=api … claimpilot          # FastAPI
#
# Two things are done at build time rather than at boot, and both matter for a free-tier
# deployment where cold starts are user-visible:
#
#   1. The policy index is built into the image. `python policy_store.py` chunks the four
#      synthetic policy documents into ChromaDB, which also downloads Chroma's embedding
#      model. Doing it here means the container starts with the RAG index already warm and
#      never downloads a model at runtime. It needs no API key — the embedder is local.
#   2. The image runs as a non-root user that owns /app. Hugging Face Spaces runs
#      containers as uid 1000 and will not let the app write to a root-owned tree; SQLite
#      and the upload directory both need to be writable.

FROM python:3.11-slim

# PYTHONDONTWRITEBYTECODE keeps a read-only-ish tree clean; PYTHONUNBUFFERED means the logs
# a platform shows you are the logs as they happen, not as they flush.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HOME=/home/claimpilot \
    APP_MODE=ui \
    PORT=7860

RUN useradd --create-home --uid 1000 claimpilot

# A compiler, because ChromaDB's vector index has no wheel on every platform and a source
# build with no toolchain fails in a way that reads like a dependency problem.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

# Editable, so the modules resolve to /app rather than to a second copy in site-packages:
# one tree in the image, and the paths in a traceback are the paths in the repo.
RUN pip install --upgrade pip && pip install -e .

# Fetch the embedding model first. Chroma would download it lazily during ingestion, but it
# does so with no retry budget, and a single slow chunk fails the build — which is exactly
# what happened the first time this image was built. `prefetch_model.py` retries and verifies
# the checksum, then ingestion finds the archive already cached.
RUN python scripts/prefetch_model.py

# Build the clause index, then hand the whole tree — including Chroma's model cache — to
# the unprivileged user the container runs as.
RUN python policy_store.py --reset \
    && chown -R claimpilot:claimpilot /app /home/claimpilot

USER claimpilot

EXPOSE 7860

# Streamlit and FastAPI each expose a health endpoint; poll whichever this container is.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c \
    "import os, urllib.request as u; port = os.environ.get('PORT', '7860'); path = '/health' if os.environ.get('APP_MODE') == 'api' else '/_stcore/health'; u.urlopen(f'http://127.0.0.1:{port}{path}')"

# Shell form on purpose: $PORT is set by the platform (Render assigns one, Spaces expects
# 7860) and must be expanded at start, not baked in at build.
CMD if [ "$APP_MODE" = "api" ]; then \
        exec uvicorn api.main:app --host 0.0.0.0 --port "$PORT"; \
    else \
        exec streamlit run ui/app.py \
            --server.port "$PORT" \
            --server.address 0.0.0.0 \
            --server.headless true \
            --server.maxUploadSize 10 \
            --browser.gatherUsageStats false; \
    fi
