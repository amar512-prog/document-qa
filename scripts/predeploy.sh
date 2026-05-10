#!/usr/bin/env sh
set -e

exec alembic upgrade head
