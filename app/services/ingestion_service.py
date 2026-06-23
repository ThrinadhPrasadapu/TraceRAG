"""Ingestion orchestration: extract -> chunk -> embed -> quantize -> store.

Produces a full traceability record (chunks, float + binary embeddings, storage
footprint, and per-stage timings) for a single uploaded document.
"""
from __future__ import annotations

import time
import uuid

from sqlalchemy.orm import Session

from app.chunking import get_chunker
from app.core.constants import DOCTYPE_STRATEGY, DocType
from app.core.logging import get_logger
from app.extractors import get_extractor
from app.schemas.ingestion import (
    ChunkTrace,
    IngestionResponse,
    StorageSummary,
    TimingBreakdown,
)
from app.services.embedding_service import get_embedding_service
from app.services.storage_service import StorageService

logger = get_logger(__name__)


class IngestionService:
    def __init__(self) -> None:
        self.storage = StorageService()
        self.embedder = get_embedding_service()

    def ingest(
        self,
        db: Session,
        *,
        doc_type: DocType,
        source: str,
        data: bytes | None = None,
        url: str | None = None,
        include_embeddings: bool = False,
    ) -> IngestionResponse:
        document_id = uuid.uuid4()
        logger.info("Ingest start: type=%s source=%s id=%s", doc_type.value, source, document_id)

        # 1. Extract
        t0 = time.perf_counter()
        extractor = get_extractor(doc_type)
        document = extractor.extract(data=data, source=source, url=url)
        t_extract = _ms(t0)

        # 2. Chunk (strategy associated with the doc type)
        t1 = time.perf_counter()
        chunker = get_chunker(doc_type)
        chunks = chunker.chunk(document)
        t_chunk = _ms(t1)
        if not chunks:
            raise ValueError("No chunks were produced from the document (empty or unreadable content).")

        # 3. Embed
        t2 = time.perf_counter()
        embeddings = self.embedder.embed_documents([c.content for c in chunks])
        t_embed = _ms(t2)

        # 4. Quantize + store
        t3 = time.perf_counter()
        per_chunk, storage_summary = self.storage.persist(
            db,
            doc_type=doc_type,
            document_id=document_id,
            source=document.source,
            chunks=chunks,
            embeddings=embeddings,
        )
        t_store = _ms(t3)

        chunk_traces = [self._to_trace(rec, include_embeddings) for rec in per_chunk]
        total = t_extract + t_chunk + t_embed + t_store

        return IngestionResponse(
            document_id=document_id,
            source=document.source,
            doc_type=doc_type.value,
            chunking_strategy=DOCTYPE_STRATEGY[doc_type].value,
            num_chunks=len(chunks),
            extraction={
                "char_count": document.char_count,
                "section_count": len(document.sections),
                **document.metadata,
            },
            chunks=chunk_traces,
            storage=StorageSummary(**storage_summary),
            timings=TimingBreakdown(
                extraction_ms=round(t_extract, 2),
                chunking_ms=round(t_chunk, 2),
                embedding_ms=round(t_embed, 2),
                storage_ms=round(t_store, 2),
                total_ms=round(total, 2),
            ),
        )

    @staticmethod
    def _to_trace(rec: dict, include_embeddings: bool) -> ChunkTrace:
        return ChunkTrace(
            chunk_index=rec["chunk_index"],
            content=rec["content"],
            content_chars=rec["content_chars"],
            content_bytes=rec["content_bytes"],
            embedding_dim=rec["embedding_dim"],
            embedding_preview=rec["embedding_preview"],
            embedding=rec["embedding"] if include_embeddings else None,
            binary_embedding=rec["binary_embedding"],
            float_bytes=rec["float_bytes"],
            binary_bytes=rec["binary_bytes"],
            compression_ratio=rec["compression_ratio"],
            metadata=rec["metadata"],
        )


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0
