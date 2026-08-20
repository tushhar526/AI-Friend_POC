#!/usr/bin/env sh
# Entrypoint for the test image: runs the pytest suite against the compose `db`
# service (override DATABASE_URL to point at the Postgres container).
set -e

export DATABASE_URL="${DATABASE_URL:-postgresql+asyncpg://postgres:postgres@db:5432/aifriend_test}"
export EMBEDDING_PROVIDER="${EMBEDDING_PROVIDER:-hash}"
export WORKER_ENABLED="${WORKER_ENABLED:-false}"
export RATE_LIMIT_PER_MINUTE="${RATE_LIMIT_PER_MINUTE:-10000}"
export STT_PROVIDER="${STT_PROVIDER:-mock}"
export TTS_PROVIDER="${TTS_PROVIDER:-mock}"

exec uv run pytest "$@"
