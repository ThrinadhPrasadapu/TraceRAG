"""Domain constants: document types and their associated chunking strategies."""
from __future__ import annotations

from enum import Enum


class DocType(str, Enum):
    PDF = "pdf"
    WORD = "word"
    EXCEL = "excel"
    IMAGE = "image"
    LINK = "link"


class ChunkingStrategy(str, Enum):
    HIERARCHICAL = "hierarchical"   # markdown header-aware recursive (pdf, word, link)
    TABULAR = "tabular"             # sheet/row grouping with header context (excel)
    WHOLE_IMAGE = "whole_image"     # one chunk per image from OCR'd text (image)


# The chunking strategy associated with each document type.
DOCTYPE_STRATEGY: dict[DocType, ChunkingStrategy] = {
    DocType.PDF: ChunkingStrategy.HIERARCHICAL,
    DocType.WORD: ChunkingStrategy.HIERARCHICAL,
    DocType.LINK: ChunkingStrategy.HIERARCHICAL,
    DocType.EXCEL: ChunkingStrategy.TABULAR,
    DocType.IMAGE: ChunkingStrategy.WHOLE_IMAGE,
}

# Accepted upload content extensions per type (best-effort validation).
DOCTYPE_EXTENSIONS: dict[DocType, tuple[str, ...]] = {
    DocType.PDF: (".pdf",),
    DocType.WORD: (".docx", ".doc"),
    DocType.EXCEL: (".xlsx", ".xls", ".csv"),
    DocType.IMAGE: (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"),
    DocType.LINK: (),  # not a file upload
}
