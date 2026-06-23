"""Image ingestion endpoint (OCR -> whole-image chunking)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_ingestion_service, read_upload, run_file_ingestion
from app.core.constants import DocType
from app.core.database import get_db
from app.schemas.ingestion import IngestionResponse
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/ingest/images", tags=["ingestion: images"])


@router.post("", response_model=IngestionResponse, summary="Ingest an image (OCR text, whole-image chunking)")
async def ingest_image(
    file: UploadFile = File(..., description="Image file (png/jpg/...)"),
    include_embeddings: bool = Query(False, description="Include full float embeddings in response."),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestionResponse:
    data = await read_upload(file, DocType.IMAGE)
    return run_file_ingestion(
        service=service,
        db=db,
        doc_type=DocType.IMAGE,
        filename=file.filename or "upload.png",
        data=data,
        include_embeddings=include_embeddings,
    )
