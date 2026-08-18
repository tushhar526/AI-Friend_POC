#!/bin/sh
set -euo pipefail

echo "[api] waiting for database..."
python - <<'PY'
import asyncio
import os
import sys
import time

import asyncpg

url = os.environ["DATABASE_URL"].replace("postgresql+asyncpg://", "postgresql://")


async def try_ping() -> None | Exception:
    try:
        conn = await asyncpg.connect(url, timeout=5)
    except Exception as exc:
        return exc
    await conn.close()
    return None


for attempt in range(30):
    error = asyncio.run(try_ping())
    if error is None:
        break
    if attempt == 29:
        print(f"[api] database not reachable: {error}", file=sys.stderr)
        raise SystemExit(1)
    time.sleep(1)
PY

echo "[api] applying migrations..."
python -m alembic upgrade head

echo "[api] verifying schema..."
if ! python docker/check_tables.py; then
  echo "[api] schema empty but migration up-to-date; resetting revision..."
  python -m alembic stamp base
  python -m alembic upgrade head
fi

echo "[api] starting uvicorn on :8000"
exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000