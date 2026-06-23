"""Extraction interfaces and result types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExtractedSection:
    """A logically distinct unit of an extracted document.

    For markdown-style docs there is typically one section holding the whole
    markdown; for Excel there is one section per sheet; for images one section
    per page/image. Chunkers consume sections so they can preserve structure.
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    """Normalized output of an extractor."""

    source: str                       # filename or URL
    doc_type: str                     # DocType value
    sections: list[ExtractedSection]  # ordered logical sections
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)

    @property
    def char_count(self) -> int:
        return sum(len(s.text) for s in self.sections)


class BaseExtractor(ABC):
    """Extractor contract. Implementations receive raw input and return a
    normalized :class:`ExtractedDocument`."""

    @abstractmethod
    def extract(self, *, data: bytes | None = None, source: str, url: str | None = None) -> ExtractedDocument:
        ...
