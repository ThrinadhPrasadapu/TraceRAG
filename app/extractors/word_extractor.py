"""Word (.docx) -> Markdown-ish extraction via python-docx.

Headings are mapped to markdown ``#`` levels and tables are rendered as
markdown tables so the hierarchical chunker can preserve document structure.
"""
from __future__ import annotations

import io

from app.extractors.base import BaseExtractor, ExtractedDocument, ExtractedSection


class WordExtractor(BaseExtractor):
    def extract(self, *, data: bytes | None = None, source: str, url: str | None = None) -> ExtractedDocument:
        if data is None:
            raise ValueError("WordExtractor requires file bytes.")

        import docx  # python-docx

        document = docx.Document(io.BytesIO(data))
        lines: list[str] = []

        for block in self._iter_blocks(document):
            lines.append(block)

        markdown = "\n\n".join(line for line in lines if line.strip())
        return ExtractedDocument(
            source=source,
            doc_type="word",
            sections=[ExtractedSection(text=markdown, metadata={"format": "markdown"})],
            metadata={
                "paragraph_count": len(document.paragraphs),
                "table_count": len(document.tables),
                "char_count": len(markdown),
            },
        )

    @staticmethod
    def _iter_blocks(document) -> list[str]:
        blocks: list[str] = []

        for para in document.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower()
            if style.startswith("heading"):
                # "Heading 2" -> level 2
                try:
                    level = int(style.split()[-1])
                except (ValueError, IndexError):
                    level = 1
                level = max(1, min(level, 6))
                blocks.append(f"{'#' * level} {text}")
            elif style.startswith("title"):
                blocks.append(f"# {text}")
            else:
                blocks.append(text)

        for table in document.tables:
            blocks.append(WordExtractor._table_to_markdown(table))

        return blocks

    @staticmethod
    def _table_to_markdown(table) -> str:
        rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in table.rows]
        if not rows:
            return ""
        header, *body = rows
        md = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
        md += ["| " + " | ".join(r) + " |" for r in body]
        return "\n".join(md)
