#!/usr/bin/env sh
set -e

SERVICE_ROLE_VALUE="${SERVICE_ROLE:-api}"

case "${SERVICE_ROLE_VALUE}" in
  api)
    exec ./scripts/start-api.sh
    ;;
  worker)
    exec ./scripts/start-worker.sh
    ;;
  *)
    echo "Unsupported SERVICE_ROLE: ${SERVICE_ROLE_VALUE}" >&2
    echo "Expected one of: api, worker" >&2
    exit 1
    ;;
esac
