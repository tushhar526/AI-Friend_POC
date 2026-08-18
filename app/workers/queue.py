import asyncio
import logging

from app.db import repositories as repo
from app.db.session import AsyncSessionLocal
from app.memory.extraction import process_memory_job

logger = logging.getLogger("app.workers")

CLEANUP_INTERVAL_SECONDS = 600


class Worker:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[dict] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._running = False

    async def start(self) -> None:
        self._running = True
        self._tasks.append(asyncio.create_task(self._process_loop(), name="memory-worker"))
        self._tasks.append(asyncio.create_task(self._cleanup_loop(), name="cleanup-worker"))
        logger.info("worker started")

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("worker stopped")

    def enqueue(self, job: dict) -> None:
        if not self._running:
            return
        self._queue.put_nowait(job)

    async def _process_loop(self) -> None:
        while self._running:
            job = await self._queue.get()
            try:
                await self._run(job)
            except Exception:
                logger.exception("job failed: %s", job.get("kind"))
            finally:
                self._queue.task_done()

    async def _run(self, job: dict) -> None:
        if job.get("kind") != "memory_extraction":
            return
        async with AsyncSessionLocal() as session:
            await process_memory_job(session, job["conversation_id"], job["turn_ids"])
            await session.commit()

    async def _cleanup_loop(self) -> None:
        while self._running:
            await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
            try:
                async with AsyncSessionLocal() as session:
                    expired = await repo.expire_temporary_memories(session)
                    await session.commit()
                    if expired:
                        logger.info("expired %d temporary memories", expired)
            except Exception:
                logger.exception("cleanup job failed")


_worker: Worker | None = None


def get_worker() -> Worker:
    global _worker
    if _worker is None:
        _worker = Worker()
    return _worker