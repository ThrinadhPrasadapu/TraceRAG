"""Image -> text via OCR (pytesseract), with graceful degradation.

Text embeddings need text, so we OCR the image. If Tesseract is not installed
on the host, we fall back to a descriptive placeholder built from image
metadata so ingestion still succeeds (and the limitation is recorded in the
chunk metadata for traceability).
"""
from __future__ import annotations

import io

from app.core.logging import get_logger
from app.extractors.base import BaseExtractor, ExtractedDocument, ExtractedSection

logger = get_logger(__name__)


class ImageExtractor(BaseExtractor):
    def extract(self, *, data: bytes | None = None, source: str, url: str | None = None) -> ExtractedDocument:
        if data is None:
            raise ValueError("ImageExtractor requires file bytes.")

        from PIL import Image

        image = Image.open(io.BytesIO(data))
        width, height = image.size
        ocr_text, ocr_ok = self._ocr(image)

        if ocr_text.strip():
            text = ocr_text.strip()
        else:
            text = f"Image '{source}' ({width}x{height}, mode={image.mode}) with no extractable text."

        return ExtractedDocument(
            source=source,
            doc_type="image",
            sections=[
                ExtractedSection(
                    text=text,
                    metadata={
                        "width": width,
                        "height": height,
                        "mode": image.mode,
                        "ocr_used": ocr_ok,
                    },
                )
            ],
            metadata={"width": width, "height": height, "ocr_used": ocr_ok, "char_count": len(text)},
        )

    @staticmethod
    def _ocr(image) -> tuple[str, bool]:
        try:
            import pytesseract

            return pytesseract.image_to_string(image), True
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("OCR unavailable (%s); storing image metadata only.", exc)
            return "", False
