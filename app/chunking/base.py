"""Chunking interfaces and the :class:`Chunk` result type."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.extractors.base import ExtractedDocument


@dataclass
class Chunk:
    """A single chunk ready for embedding + storage."""

    index: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_bytes(self) -> int:
        return len(self.content.encode("utf-8"))


class BaseChunker(ABC):
    """Chunker contract: an extracted document -> ordered chunks."""

    strategy_name: str = "base"

    @abstractmethod
    def chunk(self, document: ExtractedDocument) -> list[Chunk]:
        ...
