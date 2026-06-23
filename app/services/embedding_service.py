"""Embedding generation via LangChain HuggingFace embeddings.

The model is loaded lazily once and reused (a singleton), since loading the
sentence-transformers weights is expensive. ``bge-*`` models are trained for
cosine similarity on L2-normalized embeddings; normalization is configurable.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_embedder():
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Loading embedding model: %s", settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": settings.embedding_normalize},
    )


class EmbeddingService:
    """Produces float32 embeddings for chunk texts and queries."""

    def __init__(self) -> None:
        self.dim = settings.embedding_dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = _get_embedder().embed_documents(texts)
        arr = np.asarray(vectors, dtype=np.float32)
        self._validate_dim(arr)
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        vector = _get_embedder().embed_query(text)
        arr = np.asarray(vector, dtype=np.float32)
        self._validate_dim(arr.reshape(1, -1))
        return arr

    def _validate_dim(self, arr: np.ndarray) -> None:
        if arr.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dim mismatch: model produced {arr.shape[1]}, "
                f"config EMBEDDING_DIM={self.dim}. Update EMBEDDING_DIM."
            )


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
