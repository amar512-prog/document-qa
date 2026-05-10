#!/usr/bin/env bash
set -euo pipefail

export PORT="${PORT:-7860}"
export DATABASE_URL="${DATABASE_URL:-postgresql+psycopg://docqa:docqa@127.0.0.1:5432/docqa}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/0}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://router.huggingface.co/v1}"
export OPENAI_MODEL="${OPENAI_MODEL:-openai/gpt-oss-20b}"
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-infgrad/Jasper-Token-Compression-600M}"
export HF_INFERENCE_PROVIDER="${HF_INFERENCE_PROVIDER:-auto}"
export HF_EMBEDDING_MODEL="${HF_EMBEDDING_MODEL:-Qwen/Qwen3-Embedding-8B}"

POSTGRES_VERSION="$(ls /etc/postgresql | sort -V | tail -n 1)"

pg_ctlcluster "${POSTGRES_VERSION}" main start || true

su postgres -c "psql -tc \"SELECT 1 FROM pg_roles WHERE rolname='docqa'\" | grep -q 1 || psql -c \"CREATE USER docqa WITH PASSWORD 'docqa';\""
su postgres -c "psql -tc \"SELECT 1 FROM pg_database WHERE datname='docqa'\" | grep -q 1 || createdb -O docqa docqa"
su postgres -c "psql -c \"ALTER USER postgres WITH PASSWORD 'postgres';\""
su postgres -c "psql -c \"ALTER USER docqa WITH PASSWORD 'docqa';\""
su postgres -c "psql -c \"GRANT ALL PRIVILEGES ON DATABASE docqa TO docqa;\""

redis-server --daemonize yes --bind 127.0.0.1 --port 6379 --save '' --appendonly no

alembic upgrade head
./scripts/start-worker.sh &

exec ./scripts/start-api.sh
