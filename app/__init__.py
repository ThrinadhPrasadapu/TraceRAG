"""Ingestion-Traceability: a FastAPI service for traceable document ingestion.

Tracks chunking, embeddings, binary quantization and storage footprint per
document type, backed by Supabase Postgres + pgvector, with a hybrid
binary->float->rerank->LLM retrieval pipeline.
"""

__version__ = "0.1.0"
