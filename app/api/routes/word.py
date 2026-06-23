"""Word (.docx) ingestion endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_ingestion_service, read_upload, run_file_ingestion
from app.core.constants import DocType
from app.core.database import get_db
from app.schemas.ingestion import IngestionResponse
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/ingest/word", tags=["ingestion: word"])


@router.post("", response_model=IngestionResponse, summary="Ingest a Word doc (hierarchical chunking)")
async def ingest_word(
    file: UploadFile = File(..., description="Word .docx document"),
    include_embeddings: bool = Query(False, description="Include full float embeddings in response."),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestionResponse:
    data = await read_upload(file, DocType.WORD)
    return run_file_ingestion(
        service=service,
        db=db,
        doc_type=DocType.WORD,
        filename=file.filename or "upload.docx",
        data=data,
        include_embeddings=include_embeddings,
    )
