"""Resolve the correct extractor for a document type."""
from __future__ import annotations

from app.core.constants import DocType
from app.extractors.base import BaseExtractor
from app.extractors.excel_extractor import ExcelExtractor
from app.extractors.image_extractor import ImageExtractor
from app.extractors.link_extractor import LinkExtractor
from app.extractors.pdf_extractor import PdfExtractor
from app.extractors.word_extractor import WordExtractor

_EXTRACTORS: dict[DocType, type[BaseExtractor]] = {
    DocType.PDF: PdfExtractor,
    DocType.WORD: WordExtractor,
    DocType.EXCEL: ExcelExtractor,
    DocType.IMAGE: ImageExtractor,
    DocType.LINK: LinkExtractor,
}


def get_extractor(doc_type: DocType) -> BaseExtractor:
    try:
        return _EXTRACTORS[doc_type]()
    except KeyError as exc:  # pragma: no cover
        raise ValueError(f"No extractor for document type: {doc_type}") from exc
