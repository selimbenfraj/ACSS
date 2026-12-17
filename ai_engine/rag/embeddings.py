"""Explicit local embedding provider contract; no fallback or auto-download."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import math


EMBEDDING_MODEL_ID = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSION = 384


class EmbeddingUnavailable(RuntimeError):
    pass


class EmbeddingProvider(Protocol):
    model_id: str
    revision: str
    dimension: int

    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...


def validate_vectors(vectors: list[list[float]], *, expected_dimension: int) -> None:
    for vector in vectors:
        if len(vector) != expected_dimension or any(not math.isfinite(value) for value in vector):
            raise ValueError("embedding provider returned an invalid vector")


@dataclass
class LocalE5SmallProvider:
    """Load the expected model from the local cache only, never from the network."""

    model_id: str = EMBEDDING_MODEL_ID
    revision: str = "local-cache"
    dimension: int = EMBEDDING_DIMENSION
    device: str = "cpu"
    model_path: str | None = None
    _model: object | None = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise EmbeddingUnavailable("sentence-transformers and a local E5 model cache are required") from None
        try:
            self._model = SentenceTransformer(
                self.model_path or self.model_id,
                device=self.device,
                local_files_only=True,
            )
        except Exception:
            raise EmbeddingUnavailable("the configured multilingual E5 model is not available in the local cache") from None
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension != self.dimension:
            self._model = None
            raise EmbeddingUnavailable("the local embedding model has an incompatible vector dimension")
        return self._model

    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("embedding input must contain non-empty strings")
        model = self._load()
        vectors = model.encode([f"{prefix}: {text}" for text in texts], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        result = vectors.tolist()
        validate_vectors(result, expected_dimension=self.dimension)
        return result

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "query")

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "passage")
