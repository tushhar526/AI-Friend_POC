"""Milvus vector-store provider.

Optional: requires `pymilvus` (install with `uv sync --extra milvus`). The
module imports cleanly without the SDK; any operation raises a
`VectorStoreError` with an actionable message instead of an ImportError.
"""

import logging
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import VectorStoreError
from app.vector.base import VectorRecord, VectorSearchResult, VectorStore

logger = logging.getLogger("app.vector")

_IMPORT_HINT = (
    "Milvus provider requires the pymilvus package. "
    "Install it with `uv sync --extra milvus` and set VECTOR_STORE_PROVIDER=milvus."
)


class MilvusVectorStore(VectorStore):
    name = "milvus"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = None
        self._collection = self._settings.milvus_collection or "memories"
        self._dim = self._settings.milvus_dim

    def _connect(self):
        if self._client is not None:
            return self._client
        try:
            from pymilvus import AsyncMilvusClient
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise VectorStoreError(
                _IMPORT_HINT, provider="milvus", operation="connect"
            ) from exc

        client = AsyncMilvusClient(
            uri=self._settings.milvus_uri or "http://localhost:19530",
            token=self._settings.milvus_token or None,
        )
        self._client = client
        return client

    async def _ensure_collection(self) -> None:
        client = self._connect()
        if await client.has_collection(self._collection):
            return
        await client.create_collection(
            self._collection,
            dimension=self._dim,
            metric_type="COSINE",
            primary_field_name="id",
            vector_field_name="vector",
            id_type="string",
            max_length=64,
        )
        logger.info("created milvus collection %s (dim=%d)", self._collection, self._dim)

    @staticmethod
    def _filter_expr(filters: dict[str, Any] | None) -> str | None:
        filters = filters or {}
        user_id = filters.get("user_id")
        if user_id is None:
            return None
        return f'user_id == "{user_id}"'

    async def upsert(self, records: list[VectorRecord]) -> int:
        if not records:
            return 0
        try:
            await self._ensure_collection()
            data = [
                {
                    "id": record.id,
                    "vector": record.vector,
                    "user_id": str(record.metadata.get("user_id", "")),
                    "model": record.metadata.get("model", self.name),
                }
                for record in records
            ]
            await self._client.upsert(self._collection, data=data)
            return len(records)
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK surfaces many shapes
            raise VectorStoreError(
                f"Milvus upsert failed: {exc}",
                provider="milvus",
                operation="upsert",
            ) from exc

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        try:
            await self._ensure_collection()
            expr = self._filter_expr(filters)
            results = await self._client.search(
                self._collection,
                data=[query_vector],
                limit=top_k,
                filter=expr,
                output_fields=["user_id", "model"],
                search_params={"metric_type": "COSINE"},
            )
            hits = results[0] if results else []
            return [
                VectorSearchResult(
                    id=str(hit.get("id")),
                    score=1.0 - float(hit.get("distance", 1.0)),
                    metadata={"user_id": hit.get("user_id", ""), "model": hit.get("model", self.name)},
                )
                for hit in hits
            ]
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Milvus search failed: {exc}",
                provider="milvus",
                operation="search",
            ) from exc

    async def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            await self._ensure_collection()
            await self._client.delete(self._collection, ids=ids)
            return len(ids)
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Milvus delete failed: {exc}",
                provider="milvus",
                operation="delete",
            ) from exc