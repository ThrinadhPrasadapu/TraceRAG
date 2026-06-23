"""Request/response schemas for the hybrid retrieval pipeline."""
from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.core.constants import DocType


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    doc_type: DocType = Field(description="Which document-type table to search.")
    hamming_top_k: int | None = Field(default=None, ge=1, le=1000)
    cosine_top_k: int | None = Field(default=None, ge=1, le=500)
    rerank_top_k: int | None = Field(default=None, ge=1, le=100)
    generate_answer: bool = Field(default=True, description="Run the final LLM answer stage.")


class RetrievedChunk(BaseModel):
    id: UUID
    source: str
    chunk_index: int
    content: str
    hamming_distance: float | None = None
    cosine_distance: float | None = None
    cosine_similarity: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = {}


class StageTrace(BaseModel):
    stage: str
    description: str
    candidates_in: int
    candidates_out: int
    elapsed_ms: float


class RetrievalResponse(BaseModel):
    query: str
    doc_type: str
    answer: str | None = None
    contexts: list[RetrievedChunk]
    pipeline: list[StageTrace]
    total_ms: float
