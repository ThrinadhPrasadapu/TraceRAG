"""Cross-encoder reranking (stage 3 of retrieval).

A cross-encoder jointly encodes (query, passage) pairs and scores relevance
directly, which is more accurate than the bi-encoder cosine score used for
candidate generation. Loaded lazily and cached.
"""
from __future__ import annotations

from functools import lru_cache

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_cross_encoder():
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker model: %s", settings.reranker_model)
    return CrossEncoder(settings.reranker_model, device=settings.reranker_device)


class Reranker:
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """Score each candidate against the query and return the top_k, sorted
        descending by rerank score. Each candidate dict must have ``content``."""
        if not candidates:
            return []
        model = _get_cross_encoder()
        pairs = [(query, c["content"]) for c in candidates]
        scores = model.predict(pairs)
        for cand, score in zip(candidates, scores):
            cand["rerank_score"] = float(score)
        ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return ranked[:top_k]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
