import asyncio
import os
import sys

import asyncpg


async def public_table_count(url: str) -> int:
    conn = await asyncpg.connect(url)
    try:
        return await conn.fetchval(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name <> 'alembic_version'"
        )
    finally:
        await conn.close()


def main() -> int:
    url = os.environ["DATABASE_URL"].replace("postgresql+asyncpg://", "postgresql://")
    count = asyncio.run(public_table_count(url))
    print(f"[api] public tables: {count}")
    return 0 if count else 1


if __name__ == "__main__":
    sys.exit(main())