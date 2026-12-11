# Multi-stage production Dockerfile for TicketIQ FastAPI + ML/RAG backend
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY backend/requirements.txt /build/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /build/backend/requirements.txt


FROM python:3.12-slim AS runtime

ARG PRELOAD_EMBEDDING_MODEL=false
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    HF_HOME="/app/.cache/huggingface"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libpq5 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash ticketiq

COPY --from=builder /opt/venv /opt/venv
COPY backend /app/backend
COPY ml /app/ml
COPY scripts /app/scripts

RUN mkdir -p /app/ml/models /app/.cache/huggingface \
    && if [ "$PRELOAD_EMBEDDING_MODEL" = "true" ]; then \
         python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"; \
       fi \
    && chown -R ticketiq:ticketiq /app

USER ticketiq

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 2"]
