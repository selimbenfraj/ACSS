"""Optional Qdrant adapter with server-enforced lane and publication filters."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from ai_engine.rag.embeddings import EMBEDDING_DIMENSION


COLLECTION_NAME = "acss_knowledge_v1"
COLLECTION_CONFIG_VERSION = "acss-qdrant-cosine-384-v1"


class VectorStoreUnavailable(RuntimeError):
    pass


@dataclass
class QdrantVectorStore:
    url: str = "http://127.0.0.1:6333"
    collection_name: str = COLLECTION_NAME
    path: str | None = None
    _client: object | None = None

    def close(self) -> None:
        if self._client is not None:
            close = getattr(self._client, "close", None)
            try:
                if callable(close):
                    close()
            finally:
                self._client = None

    def _connect(self):
        if self._client is not None:
            return self._client
        try:
            from qdrant_client import QdrantClient, models
        except ImportError:
            raise VectorStoreUnavailable("qdrant-client is not installed") from None
        try:
            client = (
                QdrantClient(path=self.path)
                if self.path is not None
                else QdrantClient(url=self.url, timeout=2.0)
            )
            exists = client.collection_exists(self.collection_name)
            if not exists:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(size=EMBEDDING_DIMENSION, distance=models.Distance.COSINE),
                )
            info = client.get_collection(self.collection_name)
        except Exception:
            raise VectorStoreUnavailable("Qdrant is unavailable or the configured collection is incompatible") from None
        config = info.config.params.vectors
        if isinstance(config, dict):
            # Named-vector collections need an explicit migration/configuration;
            # never guess which vector name belongs to this index.
            raise VectorStoreUnavailable("Qdrant collection has an incompatible vector configuration")
        if getattr(config, "size", None) != EMBEDDING_DIMENSION:
            raise VectorStoreUnavailable("Qdrant collection has an incompatible vector configuration")
        self._client = client
        return client

    @staticmethod
    def _models():
        from qdrant_client import models
        return models

    def upsert(self, points: list[dict]) -> None:
        if not points:
            return
        try:
            client = self._connect()
            models = self._models()
            client.upsert(
                collection_name=self.collection_name,
                points=[models.PointStruct(id=str(uuid5(NAMESPACE_URL, item["chunk_id"])), vector=item["vector"], payload={**item["payload"], "chunk_id": item["chunk_id"]}) for item in points],
                wait=True,
            )
        except VectorStoreUnavailable:
            raise
        except Exception:
            raise VectorStoreUnavailable("Qdrant upsert failed") from None

    def search(self, vector: list[float], *, lane: str, limit: int = 20) -> list[dict]:
        try:
            client = self._connect()
            models = self._models()
            authorized = models.Filter(
                must=[models.FieldCondition(key="publication_status", match=models.MatchValue(value="APPROVED")), models.FieldCondition(key="active", match=models.MatchValue(value=True))],
                should=[models.FieldCondition(key="lane", match=models.MatchValue(value=lane)), models.FieldCondition(key="visibility_scope", match=models.MatchValue(value="SHARED_APPROVED"))],
            )
            rows = client.query_points(collection_name=self.collection_name, query=vector, query_filter=authorized, limit=limit, with_payload=True).points
        except VectorStoreUnavailable:
            raise
        except Exception:
            raise VectorStoreUnavailable("Qdrant search failed") from None
        return [{"chunk_id": str((row.payload or {}).get("chunk_id", "")), "score": float(row.score), "payload": row.payload or {}} for row in rows if (row.payload or {}).get("chunk_id")]

    def update_document_status(self, document_id: str, version: int, *, publication_status: str, active: bool) -> None:
        try:
            client = self._connect()
            models = self._models()
            selection = models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(key="document_version", match=models.MatchValue(value=version)),
            ])
            client.set_payload(collection_name=self.collection_name, payload={"publication_status": publication_status, "active": active}, points=models.FilterSelector(filter=selection), wait=True)
        except VectorStoreUnavailable:
            raise
        except Exception:
            raise VectorStoreUnavailable("Qdrant document status update failed") from None
