"""Resolve the chunking strategy associated with a document type."""
from __future__ import annotations

from app.chunking.base import BaseChunker
from app.chunking.hierarchical import HierarchicalChunker
from app.chunking.image_chunker import WholeImageChunker
from app.chunking.tabular import TabularChunker
from app.core.constants import DOCTYPE_STRATEGY, ChunkingStrategy, DocType

_CHUNKERS: dict[ChunkingStrategy, type[BaseChunker]] = {
    ChunkingStrategy.HIERARCHICAL: HierarchicalChunker,
    ChunkingStrategy.TABULAR: TabularChunker,
    ChunkingStrategy.WHOLE_IMAGE: WholeImageChunker,
}


def get_chunker(doc_type: DocType) -> BaseChunker:
    strategy = DOCTYPE_STRATEGY[doc_type]
    return _CHUNKERS[strategy]()
