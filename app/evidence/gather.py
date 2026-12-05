"""Escalate search results to real evidence, per source, where it pays.

    wikipedia   search excerpt  -> page text from the extracts API
    arxiv       abstract        -> PDF text, only for the top 2 papers
    github      description     -> README from the API
    duckduckgo  result snippet  -> fetch and parse the page, top 3 hits
    hackernews  stays a snippet

Each result ends with its best 2-3 passages for the question in
`result.passages`. `result.evidence` then returns those instead of the
snippet, and that same text is what the researcher, the critic and repair see.
Any failure leaves the snippet in place.
"""
from __future__ import annotations

import asyncio
import logging
import re
from urllib.parse import unquote, urlsplit

from app.evidence.chunk import Passage, chunk
from app.evidence.extract import extract
from app.evidence.fetch import Fetcher, get_fetcher
from app.evidence.rank import top_passages
from app.tools import sources as source_clients
from app.tools.search import SearchResult

logger = logging.getLogger(__name__)

PASSAGES_PER_PAGE = 3
ARXIV_PDF_LIMIT = 2
WEB_PAGE_LIMIT = 3


def _keep(result: SearchResult, question: str, text: str, lead: Passage | None = None) -> None:
    best = top_passages(question, chunk(text, result.url), PASSAGES_PER_PAGE - (1 if lead else 0))
    if lead:
        best = [lead, *best]
    if best:
        result.passages = [p.to_dict() for p in best]


async def _page(result: SearchResult, question: str, fetcher: Fetcher, url: str | None = None,
                lead: Passage | None = None) -> None:
    fetched = await fetcher.fetch(url or result.url)
    if not fetched.ok:
        return
    extracted = await asyncio.to_thread(extract, fetched.body, fetched.content_type, fetched.url)
    if extracted is not None:
        _keep(result, question, extracted.text, lead)


async def _wikipedia(result: SearchResult, question: str, fetcher: Fetcher) -> None:
    title = unquote(urlsplit(result.url).path.rsplit("/", 1)[-1]).replace("_", " ")
    params = {
        "action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "wiki",
        "redirects": 1, "titles": title, "format": "json",
    }
    async with source_clients._client() as client:
        response = await client.get("https://en.wikipedia.org/w/api.php", params=params)
    ok = response.status_code == 200
    fetcher.stats.record("en.wikipedia.org (api)", ok, f"http_{response.status_code}")
    if not ok:
        return
    pages = response.json().get("query", {}).get("pages", {})
    text = next((p.get("extract", "") for p in pages.values()), "")
    # "== Heading ==" -> "## Heading", so the chunker sees the sections.
    text = re.sub(r"^(={2,6})\s*(.+?)\s*\1\s*$", lambda m: "#" * len(m.group(1)) + " " + m.group(2), text, flags=re.M)
    if text:
        _keep(result, question, text)


async def _github(result: SearchResult, question: str, fetcher: Fetcher) -> None:
    match = re.match(r"https://github\.com/([^/]+/[^/#?]+)", result.url)
    if not match:
        return
    async with source_clients._client(headers={"Accept": "application/vnd.github.raw+json"}) as client:
        response = await client.get(f"https://api.github.com/repos/{match.group(1)}/readme")
    ok = response.status_code == 200
    fetcher.stats.record("api.github.com (readme)", ok, f"http_{response.status_code}")
    if not ok:
        return
    lead = Passage(result.url, "Repository description", 0, 0, result.snippet) if result.snippet else None
    _keep(result, question, response.text[:200_000], lead)


async def _arxiv(result: SearchResult, question: str, fetcher: Fetcher) -> None:
    match = re.search(r"arxiv\.org/abs/([^?#]+)", result.url)
    if not match:
        return
    abstract = Passage(result.url, "Abstract", 0, 0, result.text or result.snippet)
    result.passages = [abstract.to_dict()]  # the abstract stays even if the PDF cannot be read
    await _page(result, question, fetcher, url=f"https://arxiv.org/pdf/{match.group(1)}", lead=abstract)


async def _safely(coro, result: SearchResult) -> None:
    try:
        await coro
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the snippet stays, the question goes on
        logger.info("evidence escalation failed url=%s error=%r", result.url, exc)


async def gather_evidence(question: str, results: list[SearchResult], fetcher: Fetcher | None = None) -> None:
    """Fill `result.passages` for the results worth reading. Mutates `results`."""
    fetcher = fetcher or get_fetcher()
    jobs = []
    seen = {"arxiv": 0, "duckduckgo": 0}
    for result in results:
        if result.passages:
            continue
        if result.source == "wikipedia":
            jobs.append(_safely(_wikipedia(result, question, fetcher), result))
        elif result.source == "github":
            jobs.append(_safely(_github(result, question, fetcher), result))
        elif result.source == "arxiv":
            seen["arxiv"] += 1
            if seen["arxiv"] <= ARXIV_PDF_LIMIT:
                jobs.append(_safely(_arxiv(result, question, fetcher), result))
        elif result.source == "duckduckgo":
            seen["duckduckgo"] += 1
            if seen["duckduckgo"] <= WEB_PAGE_LIMIT:
                jobs.append(_safely(_page(result, question, fetcher), result))
    if jobs:
        await asyncio.gather(*jobs)
        fetcher.stats.log()
