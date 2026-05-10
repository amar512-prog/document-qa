#!/usr/bin/env sh
set -e

if [ "${RUN_MIGRATIONS_ON_START:-true}" = "true" ]; then
  alembic upgrade head
fi

HOST="${API_HOST:-0.0.0.0}"
PORT_VALUE="${PORT:-${API_PORT:-8000}}"

exec uvicorn app.main:app --host "${HOST}" --port "${PORT_VALUE}"
