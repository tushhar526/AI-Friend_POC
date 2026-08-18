$ErrorActionPreference = "Stop"

Write-Host "Building and starting the full stack (db + api)..." -ForegroundColor Cyan
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Stack is up. API: http://localhost:8010  (Swagger /docs, demo /demo)" -ForegroundColor Green
Write-Host "Tail logs:  docker compose logs -f api" -ForegroundColor DarkGray
Write-Host "Stop all:   docker compose down" -ForegroundColor DarkGray
Write-Host "Wipe db:    docker compose down -v" -ForegroundColor DarkGray