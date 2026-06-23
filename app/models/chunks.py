"""Per-document-type chunk tables.

Each document type gets its own physical table (per the design), but they share
an identical schema via a mixin. Every row stores:

* the chunk text and metadata,
* the full-precision embedding as ``vector(d)`` (used for cosine refine + rerank),
* the binary-quantized embedding as ``bit(d)`` (used for the Hamming prefilter),
* per-chunk storage accounting (float bytes, binary bytes, content bytes).

Keeping both the float and the binary vector is what makes the hybrid retrieval
lossless at the refine stage: the Hamming search is a cheap prefilter, and the
exact float vectors are used for the precision-sensitive cosine + rerank stages.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import BIT, Vector
from sqlalchemy import (
    DateTime,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, declared_attr, mapped_column

from app.core.config import settings
from app.core.constants import DocType
from app.core.database import Base

_DIM = settings.embedding_dim


class ChunkMixin:
    """Shared columns for every document-type chunk table."""

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # Logical grouping: all chunks produced from one uploaded document.
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), index=True, nullable=False)
    source: Mapped[str] = mapped_column(String(1024), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_metadata: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)

    # Full-precision embedding (cosine refine + exact vectors for reranking).
    embedding: Mapped[list[float]] = mapped_column(Vector(_DIM), nullable=False)
    # Binary-quantized embedding (Hamming prefilter).
    embedding_binary: Mapped[object] = mapped_column(BIT(_DIM), nullable=False)

    # Per-chunk storage accounting (bytes).
    content_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    float_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    binary_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    @declared_attr.directive
    def __table_args__(cls):  # noqa: N805
        # IVFFlat/HNSW indexes are optional and require populated data / tuning;
        # we add a plain btree on document_id (above) and leave ANN indexing to ops.
        return (
            Index(f"ix_{cls.__tablename__}_chunk", "document_id", "chunk_index"),
        )


class ChunkModel(ChunkMixin):
    """Marker base type for type hints (not a table itself)."""


class PdfChunk(Base, ChunkMixin):
    __tablename__ = "pdf_chunks"


class WordChunk(Base, ChunkMixin):
    __tablename__ = "word_chunks"


class ExcelChunk(Base, ChunkMixin):
    __tablename__ = "excel_chunks"


class ImageChunk(Base, ChunkMixin):
    __tablename__ = "image_chunks"


class LinkChunk(Base, ChunkMixin):
    __tablename__ = "link_chunks"


# Resolve the ORM class for a given document type.
MODEL_BY_DOCTYPE: dict[DocType, type] = {
    DocType.PDF: PdfChunk,
    DocType.WORD: WordChunk,
    DocType.EXCEL: ExcelChunk,
    DocType.IMAGE: ImageChunk,
    DocType.LINK: LinkChunk,
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
