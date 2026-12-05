"""Turn a fetched page into plain text with Markdown headings.

HTML goes through trafilatura (main-content extraction), with
readability-lxml as the fallback. PDFs go through PyMuPDF. A page that
yields almost no text (JavaScript-only apps, cookie walls, login pages) is
reported as unusable, and the caller keeps the search snippet.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS = 200  # under this the page gave us nothing a snippet does not
MAX_PDF_PAGES = 15  # shortcut: later pages of a long PDF are not read. upgrade: if eval shows
# answers sitting past page 15, rank pages by the question first and read the best ones.
MAX_TEXT_CHARS = 200_000

_PDF_HEADING = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d{1,2})*\.?)\s+[A-Z][A-Za-z0-9 ,:&\-]{2,60}"
    r"|Abstract|Introduction|Related Work|Background|Methods?|Experiments?|Results|Discussion|Conclusions?|References)$"
)


@dataclass
class Extracted:
    text: str  # Markdown-style: "# Heading" lines, blank lines between paragraphs
    title: str
    kind: str  # html | pdf | text


def is_pdf(body: bytes, content_type: str, url: str = "") -> bool:
    return body[:5] == b"%PDF-" or content_type == "application/pdf"


def extract(body: bytes, content_type: str = "", url: str = "") -> Extracted | None:
    """Readable text of a page, or None when there is too little of it."""
    try:
        if is_pdf(body, content_type, url):
            result = _extract_pdf(body)
        elif content_type in ("text/plain", "text/markdown"):
            result = Extracted(body.decode("utf-8", "replace"), "", "text")
        else:
            result = _extract_html(body, url)
    except Exception as exc:  # noqa: BLE001 - a page we cannot parse is just a page we skip
        logger.info("evidence_extract failed url=%s error=%r", url, exc)
        return None
    if result is None or len(result.text.strip()) < MIN_TEXT_CHARS:
        return None
    result.text = result.text.strip()[:MAX_TEXT_CHARS]
    return result


def _html_title(html: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    return " ".join(re.sub(r"<[^>]+>", "", match.group(1)).split()) if match else ""


def _extract_html(body: bytes, url: str) -> Extracted | None:
    import trafilatura

    html = body.decode("utf-8", "replace")
    title = _html_title(html)
    text = trafilatura.extract(
        html, url=url or None, output_format="markdown", include_comments=False, include_tables=True
    )
    if text and len(text.strip()) >= MIN_TEXT_CHARS:
        return Extracted(text, title, "html")
    return _extract_readability(html, title)


def _extract_readability(html: str, title: str) -> Extracted | None:
    from readability import Document

    summary = Document(html).summary(html_partial=True)
    summary = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", summary)
    # Keep headings and paragraph breaks before dropping the tags.
    summary = re.sub(r"(?i)<h([1-6])[^>]*>", lambda m: "\n\n" + "#" * int(m.group(1)) + " ", summary)
    summary = re.sub(r"(?i)</(p|div|h[1-6]|li|tr|section|article)>", "\n\n", summary)
    text = re.sub(r"<[^>]+>", " ", summary)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*\n\s*", "\n\n", text).strip()
    return Extracted(text, title, "html") if text else None


def _extract_pdf(body: bytes) -> Extracted | None:
    import pymupdf

    paragraphs: list[str] = []
    with pymupdf.open(stream=body, filetype="pdf") as doc:
        title = (doc.metadata or {}).get("title") or ""
        for page in doc.pages(0, min(MAX_PDF_PAGES, doc.page_count)):
            for block in page.get_text("blocks"):
                if block[6] != 0:  # image block
                    continue
                raw = block[4].strip()
                if not raw:
                    continue
                first_line = raw.splitlines()[0].strip()
                if _PDF_HEADING.match(first_line) and len(raw.splitlines()) <= 2:
                    paragraphs.append("## " + " ".join(raw.split()))
                    continue
                # Undo line wrapping and hyphenation inside the block.
                joined = re.sub(r"-\n(?=[a-z])", "", raw)
                paragraphs.append(" ".join(joined.split()))
    return Extracted("\n\n".join(paragraphs), title, "pdf") if paragraphs else None
