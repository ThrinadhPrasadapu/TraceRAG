"""URL -> Markdown extraction.

Fetches the page, strips boilerplate (script/style/nav/footer), and converts
the main content to markdown so the hierarchical chunker can operate on it.
"""
from __future__ import annotations

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md

from app.extractors.base import BaseExtractor, ExtractedDocument, ExtractedSection

_USER_AGENT = "Mozilla/5.0 (compatible; IngestionTraceabilityBot/0.1)"
_STRIP_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "aside", "form")


class LinkExtractor(BaseExtractor):
    def extract(self, *, data: bytes | None = None, source: str, url: str | None = None) -> ExtractedDocument:
        target = url or source
        if not target:
            raise ValueError("LinkExtractor requires a URL.")

        with httpx.Client(follow_redirects=True, timeout=30.0, headers={"User-Agent": _USER_AGENT}) as client:
            resp = client.get(target)
            resp.raise_for_status()
            html = resp.text

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(_STRIP_TAGS):
            tag.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else target
        body = soup.body or soup
        markdown = md(str(body), heading_style="ATX").strip()
        # Prepend a title heading so it participates in hierarchical chunking.
        markdown = f"# {title}\n\n{markdown}"

        return ExtractedDocument(
            source=target,
            doc_type="link",
            sections=[ExtractedSection(text=markdown, metadata={"format": "markdown", "title": title})],
            metadata={"url": target, "title": title, "char_count": len(markdown)},
        )
