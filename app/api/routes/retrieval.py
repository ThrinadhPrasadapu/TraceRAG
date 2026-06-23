"""Hybrid retrieval endpoint: Hamming -> cosine -> rerank -> LLM."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.retrieval import RetrievalRequest, RetrievalResponse
from app.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/retrieve", tags=["retrieval"])

_service = RetrievalService()


def get_retrieval_service() -> RetrievalService:
    return _service


@router.post("", response_model=RetrievalResponse, summary="Hybrid binary->float->rerank->LLM retrieval")
async def retrieve(
    payload: RetrievalRequest,
    db: Session = Depends(get_db),
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrievalResponse:
    try:
        return service.retrieve(
            db,
            query=payload.query,
            doc_type=payload.doc_type,
            hamming_top_k=payload.hamming_top_k,
            cosine_top_k=payload.cosine_top_k,
            rerank_top_k=payload.rerank_top_k,
            generate_answer=payload.generate_answer,
        )
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval failed: {exc}",
        ) from exc
