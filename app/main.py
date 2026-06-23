"""FastAPI application entrypoint.

Run with:  uvicorn app.main:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import excel, images, link, pdf, retrieval, word
from app.core.config import settings
from app.core.database import init_db
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("Starting Ingestion-Traceability (env=%s)", settings.app_env)
    init_db()  # ensure pgvector extension + per-type tables
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Ingestion-Traceability",
    version="0.1.0",
    description=(
        "Traceable document ingestion: per-type chunking, embeddings, binary "
        "quantization and storage accounting, plus a hybrid "
        "binary->float->rerank->LLM retrieval pipeline backed by Supabase pgvector."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Ingestion routes (one per document type) ----
app.include_router(pdf.router)
app.include_router(word.router)
app.include_router(excel.router)
app.include_router(images.router)
app.include_router(link.router)

# ---- Retrieval ----
app.include_router(retrieval.router)


@app.get("/health", tags=["meta"])
async def health() -> dict:
    return {
        "status": "ok",
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "llm_provider": settings.llm_provider,
        "retrieval": {
            "hamming_top_k": settings.hamming_top_k,
            "cosine_top_k": settings.cosine_top_k,
            "rerank_top_k": settings.rerank_top_k,
        },
    }


@app.get("/", tags=["meta"])
async def root() -> dict:
    return {"service": "ingestion-traceability", "docs": "/docs"}
