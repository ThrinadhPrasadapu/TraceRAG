"""Request/response schemas for ingestion endpoints."""
from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl


class LinkIngestRequest(BaseModel):
    url: HttpUrl


class ChunkTrace(BaseModel):
    chunk_index: int
    content: str
    content_chars: int
    content_bytes: int
    embedding_dim: int
    embedding_preview: list[float] = Field(description="First 12 dims of the float embedding.")
    embedding: list[float] | None = Field(
        default=None, description="Full float embedding (only when include_embeddings=true)."
    )
    binary_embedding: str = Field(description="Sign-bit quantized embedding as a 0/1 bit string.")
    float_bytes: int
    binary_bytes: int
    compression_ratio: float | None
    metadata: dict[str, Any]


class StorageSummary(BaseModel):
    num_chunks: int
    logical: dict[str, Any]
    physical: dict[str, Any]
    human_readable: dict[str, Any]


class TimingBreakdown(BaseModel):
    extraction_ms: float
    chunking_ms: float
    embedding_ms: float
    storage_ms: float
    total_ms: float


class IngestionResponse(BaseModel):
    document_id: UUID
    source: str
    doc_type: str
    chunking_strategy: str
    num_chunks: int
    extraction: dict[str, Any]
    chunks: list[ChunkTrace]
    storage: StorageSummary
    timings: TimingBreakdown
