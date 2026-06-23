"""Hierarchical (markdown header-aware) chunking for PDF, Word and Link docs.

Two-stage:
  1. Split on markdown headers so each chunk inherits its heading breadcrumb
     (``# H1 > ## H2``), preserving document hierarchy.
  2. Recursively split any over-long section into overlapping windows so chunk
     sizes stay embedding-friendly.

The heading breadcrumb is prepended to each chunk's content, which materially
improves retrieval quality for hierarchical documents.
"""
from __future__ import annotations

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.chunking.base import BaseChunker, Chunk
from app.core.constants import ChunkingStrategy
from app.extractors.base import ExtractedDocument

_HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]


class HierarchicalChunker(BaseChunker):
    strategy_name = ChunkingStrategy.HIERARCHICAL.value

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, document: ExtractedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0

        for section in document.sections:
            header_docs = self._safe_header_split(section.text)
            for hdoc in header_docs:
                breadcrumb = self._breadcrumb(hdoc.metadata)
                # Further split long header-sections into windows.
                pieces = self._recursive_splitter.split_text(hdoc.page_content)
                for piece in pieces:
                    if not piece.strip():
                        continue
                    content = f"{breadcrumb}\n\n{piece}".strip() if breadcrumb else piece.strip()
                    chunks.append(
                        Chunk(
                            index=idx,
                            content=content,
                            metadata={
                                **section.metadata,
                                **{k: v for k, v in hdoc.metadata.items()},
                                "strategy": self.strategy_name,
                                "breadcrumb": breadcrumb,
                            },
                        )
                    )
                    idx += 1

        # Fallback: a document with no headers at all still yields chunks.
        if not chunks:
            for piece in self._recursive_splitter.split_text(document.full_text):
                if piece.strip():
                    chunks.append(
                        Chunk(index=idx, content=piece.strip(), metadata={"strategy": self.strategy_name})
                    )
                    idx += 1
        return chunks

    def _safe_header_split(self, text: str):
        try:
            docs = self._header_splitter.split_text(text)
            return docs if docs else self._wrap_plain(text)
        except Exception:
            return self._wrap_plain(text)

    @staticmethod
    def _wrap_plain(text: str):
        # Minimal LangChain Document-like shim so the rest of the flow is uniform.
        from langchain_core.documents import Document

        return [Document(page_content=text, metadata={})]

    @staticmethod
    def _breadcrumb(metadata: dict) -> str:
        parts = [metadata.get(h) for h in ("h1", "h2", "h3", "h4") if metadata.get(h)]
        return " > ".join(parts)
