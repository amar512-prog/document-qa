FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libgomp1 \
        postgresql \
        postgresql-contrib \
        redis-server \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY alembic ./alembic
COPY alembic.ini ./alembic.ini
COPY app ./app
COPY sample_docs ./sample_docs
COPY scripts ./scripts
COPY start-space.sh ./start-space.sh
COPY README.md ./README.md

RUN chmod +x ./scripts/start-api.sh ./scripts/start-worker.sh ./start-space.sh

ENV APP_ENV=production \
    DEMO_MODE=true \
    SERVICE_ROLE=api \
    RUN_MIGRATIONS_ON_START=false \
    DATABASE_URL=postgresql+psycopg://docqa:docqa@127.0.0.1:5432/docqa \
    REDIS_URL=redis://127.0.0.1:6379/0 \
    CELERY_CONCURRENCY=1 \
    HF_INFERENCE_PROVIDER=auto \
    OPENAI_BASE_URL=https://router.huggingface.co/v1 \
    OPENAI_MODEL=openai/gpt-oss-20b \
    HF_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B \
    EMBEDDING_MODEL=infgrad/Jasper-Token-Compression-600M \
    EMBEDDING_DEVICE=cpu \
    EMBEDDING_BATCH_SIZE=2 \
    EMBEDDING_TRUST_REMOTE_CODE=true

EXPOSE 7860

CMD ["./start-space.sh"]
