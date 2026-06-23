"""Chunking strategies, selected per document type."""
from app.chunking.base import Chunk
from app.chunking.factory import get_chunker

__all__ = ["Chunk", "get_chunker"]
