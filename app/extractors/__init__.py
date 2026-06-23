"""Document extractors: raw bytes / URL -> normalized text (usually markdown)."""
from app.extractors.base import ExtractedDocument, ExtractedSection
from app.extractors.factory import get_extractor

__all__ = ["ExtractedDocument", "ExtractedSection", "get_extractor"]
