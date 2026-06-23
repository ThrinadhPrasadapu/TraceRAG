"""Tabular chunking for Excel/CSV.

Each chunk is a group of rows from a single sheet, serialized with the column
headers repeated into each row (``col: value | col: value``) and prefixed with
the sheet name. Repeating headers per row keeps every chunk self-describing,
which is important once the chunk is divorced from its sheet during retrieval.
"""
from __future__ import annotations

from app.chunking.base import BaseChunker, Chunk
from app.core.constants import ChunkingStrategy
from app.extractors.base import ExtractedDocument


class TabularChunker(BaseChunker):
    strategy_name = ChunkingStrategy.TABULAR.value

    def __init__(self, rows_per_chunk: int = 20) -> None:
        self.rows_per_chunk = rows_per_chunk

    def chunk(self, document: ExtractedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0

        for section in document.sections:
            sheet = section.metadata.get("sheet_name", "Sheet")
            columns = section.metadata.get("columns", [])
            records = section.metadata.get("records", [])

            if not records:
                # Empty sheet: still emit a marker chunk for traceability.
                chunks.append(
                    Chunk(
                        index=idx,
                        content=f"Sheet '{sheet}' columns: {', '.join(columns) or '(none)'} — no rows.",
                        metadata={"sheet_name": sheet, "strategy": self.strategy_name, "row_range": [0, 0]},
                    )
                )
                idx += 1
                continue

            for start in range(0, len(records), self.rows_per_chunk):
                batch = records[start : start + self.rows_per_chunk]
                lines = [f"Sheet: {sheet}", f"Columns: {', '.join(columns)}", ""]
                for r_offset, row in enumerate(batch):
                    cells = " | ".join(f"{col}: {row.get(col, '')}" for col in columns)
                    lines.append(f"Row {start + r_offset + 1}: {cells}")
                chunks.append(
                    Chunk(
                        index=idx,
                        content="\n".join(lines),
                        metadata={
                            "sheet_name": sheet,
                            "strategy": self.strategy_name,
                            "row_range": [start + 1, start + len(batch)],
                            "columns": columns,
                        },
                    )
                )
                idx += 1
        return chunks
