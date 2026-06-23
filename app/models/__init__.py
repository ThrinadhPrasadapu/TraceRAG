"""ORM models. Importing this package registers all tables on Base.metadata."""
from app.models.chunks import (
    ChunkModel,
    ExcelChunk,
    ImageChunk,
    LinkChunk,
    PdfChunk,
    WordChunk,
    MODEL_BY_DOCTYPE,
)

__all__ = [
    "ChunkModel",
    "PdfChunk",
    "WordChunk",
    "ExcelChunk",
    "ImageChunk",
    "LinkChunk",
    "MODEL_BY_DOCTYPE",
]
