"""PDF -> Markdown extraction via PyMuPDF.

Uses ``pymupdf4llm`` to produce structure-preserving markdown (headings, lists,
tables), which is what the hierarchical chunker relies on. Falls back to plain
PyMuPDF text extraction if the markdown helper is unavailable.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from app.core.logging import get_logger
from app.extractors.base import BaseExtractor, ExtractedDocument, ExtractedSection

logger = get_logger(__name__)


class PdfExtractor(BaseExtractor):
    def extract(self, *, data: bytes | None = None, source: str, url: str | None = None) -> ExtractedDocument:
        if data is None:
            raise ValueError("PdfExtractor requires file bytes.")

        markdown, page_count = self._to_markdown(data)
        return ExtractedDocument(
            source=source,
            doc_type="pdf",
            sections=[ExtractedSection(text=markdown, metadata={"format": "markdown"})],
            metadata={"page_count": page_count, "char_count": len(markdown)},
        )

    def _to_markdown(self, data: bytes) -> tuple[str, int]:
        # pymupdf4llm reads from a path; write to a temp file.
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            import fitz  # PyMuPDF

            with fitz.open(tmp_path) as doc:
                page_count = doc.page_count

            try:
                import pymupdf4llm

                markdown = pymupdf4llm.to_markdown(str(tmp_path))
            except Exception as exc:  # pragma: no cover - fallback path
                logger.warning("pymupdf4llm markdown failed (%s); falling back to plain text.", exc)
                with fitz.open(tmp_path) as doc:
                    markdown = "\n\n".join(page.get_text("text") for page in doc)
            return markdown, page_count
        finally:
            tmp_path.unlink(missing_ok=True)
