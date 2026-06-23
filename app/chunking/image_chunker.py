"""Whole-image chunking.

Images carry little text, so each image section becomes a single chunk. If the
OCR'd text is unexpectedly large it is windowed to stay embedding-friendly.
"""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking.base import BaseChunker, Chunk
from app.core.constants import ChunkingStrategy
from app.extractors.base import ExtractedDocument


class WholeImageChunker(BaseChunker):
    strategy_name = ChunkingStrategy.WHOLE_IMAGE.value

    def __init__(self, max_chars: int = 2000) -> None:
        self.max_chars = max_chars
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=100)

    def chunk(self, document: ExtractedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0
        for section in document.sections:
            text = section.text.strip()
            pieces = [text] if len(text) <= self.max_chars else self._splitter.split_text(text)
            for piece in pieces:
                chunks.append(
                    Chunk(
                        index=idx,
                        content=piece,
                        metadata={**section.metadata, "strategy": self.strategy_name},
                    )
                )
                idx += 1
        return chunks
