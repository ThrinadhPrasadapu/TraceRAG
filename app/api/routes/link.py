"""Link (URL) ingestion endpoint (fetch -> markdown -> hierarchical chunking)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_ingestion_service
from app.core.constants import DocType
from app.core.database import get_db
from app.schemas.ingestion import IngestionResponse
from app.schemas.ingestion import LinkIngestRequest
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/ingest/link", tags=["ingestion: link"])


@router.post("", response_model=IngestionResponse, summary="Ingest a web page by URL (hierarchical chunking)")
async def ingest_link(
    payload: LinkIngestRequest,
    include_embeddings: bool = Query(False, description="Include full float embeddings in response."),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestionResponse:
    url = str(payload.url)
    try:
        return service.ingest(
            db,
            doc_type=DocType.LINK,
            source=url,
            url=url,
            include_embeddings=include_embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to ingest URL: {exc}",
        ) from exc
