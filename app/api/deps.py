"""Shared API dependencies and helpers for the ingestion routes."""
from __future__ import annotations

import os

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import DOCTYPE_EXTENSIONS, DocType
from app.schemas.ingestion import IngestionResponse
from app.services.ingestion_service import IngestionService

_ingestion_service = IngestionService()


def get_ingestion_service() -> IngestionService:
    return _ingestion_service


async def read_upload(file: UploadFile, doc_type: DocType) -> bytes:
    """Validate extension + size and return the file bytes."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    allowed = DOCTYPE_EXTENSIONS.get(doc_type, ())
    if allowed and ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported extension '{ext}' for {doc_type.value}. Allowed: {', '.join(allowed)}",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file upload.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_mb} MB limit.",
        )
    return data


def run_file_ingestion(
    *,
    service: IngestionService,
    db: Session,
    doc_type: DocType,
    filename: str,
    data: bytes,
    include_embeddings: bool,
) -> IngestionResponse:
    try:
        return service.ingest(
            db,
            doc_type=doc_type,
            source=filename,
            data=data,
            include_embeddings=include_embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        ) from exc
