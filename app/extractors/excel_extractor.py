"""Excel / CSV -> per-sheet sections via pandas.

Each sheet becomes one :class:`ExtractedSection` whose metadata carries the
column headers and row records; the tabular chunker turns those into
header-aware row-group chunks.
"""
from __future__ import annotations

import io

import pandas as pd

from app.extractors.base import BaseExtractor, ExtractedDocument, ExtractedSection


class ExcelExtractor(BaseExtractor):
    def extract(self, *, data: bytes | None = None, source: str, url: str | None = None) -> ExtractedDocument:
        if data is None:
            raise ValueError("ExcelExtractor requires file bytes.")

        buf = io.BytesIO(data)
        if source.lower().endswith(".csv"):
            sheets = {"Sheet1": pd.read_csv(buf)}
        else:
            sheets = pd.read_excel(buf, sheet_name=None)  # all sheets

        sections: list[ExtractedSection] = []
        total_rows = 0
        for sheet_name, df in sheets.items():
            df = df.fillna("")
            columns = [str(c) for c in df.columns]
            records = df.astype(str).to_dict(orient="records")
            total_rows += len(records)
            # A human-readable preview text plus structured payload for the chunker.
            preview = df.head(50).to_markdown(index=False) if not df.empty else "(empty sheet)"
            sections.append(
                ExtractedSection(
                    text=preview,
                    metadata={
                        "sheet_name": sheet_name,
                        "columns": columns,
                        "records": records,
                        "row_count": len(records),
                    },
                )
            )

        return ExtractedDocument(
            source=source,
            doc_type="excel",
            sections=sections,
            metadata={"sheet_count": len(sections), "total_rows": total_rows},
        )
