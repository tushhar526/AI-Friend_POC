#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "Building and starting the full stack (db + api)..."
docker compose up -d --build

echo "Stack is up. API: http://localhost:8010  (Swagger /docs, demo /demo)"
echo "Tail logs:  docker compose logs -f api"
echo "Stop all:   docker compose down"
echo "Wipe db:    docker compose down -v"