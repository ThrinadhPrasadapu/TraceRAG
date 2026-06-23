"""Persist chunks + embeddings and measure their storage footprint.

Provides two views of storage for traceability:
  * **logical** — bytes computed from the data itself (content utf-8, float32
    vector = dim*4, binary vector = ceil(dim/8)); deterministic and model-driven.
  * **physical** — bytes actually attributed by Postgres via ``pg_column_size``
    for the rows of this document, plus the whole-table size. This reflects
    real on-disk cost including per-column overhead/compression.
"""
from __future__ import annotations

import uuid

import numpy as np
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.chunking.base import Chunk
from app.core.constants import DocType
from app.models.chunks import MODEL_BY_DOCTYPE
from app.services import quantization as q


class StorageService:
    def persist(
        self,
        db: Session,
        *,
        doc_type: DocType,
        document_id: uuid.UUID,
        source: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ) -> tuple[list[dict], dict]:
        """Insert all chunks and return (per_chunk_records, storage_summary)."""
        model = MODEL_BY_DOCTYPE[doc_type]
        bits_matrix = q.binary_quantize(embeddings)
        dim = embeddings.shape[1] if embeddings.size else 0

        rows = []
        per_chunk: list[dict] = []
        total_content = total_float = total_binary = 0

        for chunk, vec, bits in zip(chunks, embeddings, bits_matrix):
            content_b = chunk.content_bytes
            float_b = q.float_bytes(dim)
            binary_b = q.packed_bytes(bits)
            total_content += content_b
            total_float += float_b
            total_binary += binary_b

            rows.append(
                model(
                    document_id=document_id,
                    source=source,
                    chunk_index=chunk.index,
                    content=chunk.content,
                    chunk_metadata=_jsonable(chunk.metadata),
                    embedding=vec.tolist(),
                    embedding_binary=q.to_pg_bit(bits),
                    content_bytes=content_b,
                    float_bytes=float_b,
                    binary_bytes=binary_b,
                )
            )
            per_chunk.append(
                {
                    "chunk_index": chunk.index,
                    "content": chunk.content,
                    "content_chars": len(chunk.content),
                    "content_bytes": content_b,
                    "embedding_dim": dim,
                    "embedding_preview": [round(float(x), 6) for x in vec[:12].tolist()],
                    "embedding": [float(x) for x in vec.tolist()],
                    "binary_embedding": q.bits_to_string(bits),
                    "float_bytes": float_b,
                    "binary_bytes": binary_b,
                    "compression_ratio": round(float_b / binary_b, 2) if binary_b else None,
                    "metadata": _jsonable(chunk.metadata),
                }
            )

        db.add_all(rows)
        db.commit()

        physical = self._physical_sizes(db, model, document_id)
        summary = {
            "num_chunks": len(chunks),
            "logical": {
                "content_bytes": total_content,
                "float_embeddings_bytes": total_float,
                "binary_embeddings_bytes": total_binary,
                "total_bytes": total_content + total_float + total_binary,
                "float_vs_binary_compression_ratio": (
                    round(total_float / total_binary, 2) if total_binary else None
                ),
                "binary_saving_bytes": total_float - total_binary,
            },
            "physical": physical,
            "human_readable": {
                "content": _humanize(total_content),
                "float_embeddings": _humanize(total_float),
                "binary_embeddings": _humanize(total_binary),
            },
        }
        return per_chunk, summary

    @staticmethod
    def _physical_sizes(db: Session, model, document_id: uuid.UUID) -> dict:
        table = model.__tablename__
        try:
            stmt = select(
                func.coalesce(func.sum(func.pg_column_size(model.content)), 0),
                func.coalesce(func.sum(func.pg_column_size(model.embedding)), 0),
                func.coalesce(func.sum(func.pg_column_size(model.embedding_binary)), 0),
            ).where(model.document_id == document_id)
            content_sz, float_sz, binary_sz = db.execute(stmt).one()

            table_sz = db.execute(
                text("SELECT pg_total_relation_size(:t)"), {"t": table}
            ).scalar_one()

            return {
                "table": table,
                "doc_content_bytes": int(content_sz),
                "doc_float_embeddings_bytes": int(float_sz),
                "doc_binary_embeddings_bytes": int(binary_sz),
                "table_total_bytes": int(table_sz),
                "table_total_human": _humanize(int(table_sz)),
            }
        except Exception as exc:  # pragma: no cover - non-fatal measurement
            return {"table": table, "error": f"size measurement unavailable: {exc}"}


def _jsonable(metadata: dict) -> dict:
    """Drop non-JSON-serializable values (e.g. large nested record lists) from
    chunk metadata so JSONB storage stays clean and bounded."""
    out = {}
    for k, v in metadata.items():
        if k == "records":  # excel raw records belong in the chunk text, not metadata
            continue
        if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _humanize(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{value:.2f} GB"
