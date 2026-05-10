#!/usr/bin/env sh
set -e

exec celery -A app.worker.celery_app.celery_app worker --loglevel=info --concurrency="${CELERY_CONCURRENCY:-1}"
