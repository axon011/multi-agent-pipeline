"""Free source clients — no API keys required.

Each search function returns list[SearchResult] with consistent shape so the
router can fan out queries in parallel and merge results uniformly.
"""

from __future__ import annotations

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import quote_plus

import httpx

from app.tools.search import SearchResult

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(10.0)
USER_AGENT = "multi-agent-pipeline/1.1 (https://github.com/axon011/multi-agent-pipeline)"


# Tests replace this with an httpx.MockTransport so no request leaves the machine.
_TRANSPORT: httpx.AsyncBaseTransport | None = None


def _client(**kwargs) -> httpx.AsyncClient:
    headers = {"User-Agent": USER_AGENT, **kwargs.pop("headers", {})}
    return httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers, transport=_TRANSPORT, **kwargs)


def _truncate(text: str, max_chars: int = 500) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def _clean_query(query: str, max_chars: int = 200) -> str:
    """Strip markdown/punctuation/dashes that break upstream search APIs.

    Handles:
      - markdown formatting (** _ ` # > \\)
      - em/en-dashes (— –) that some APIs reject or treat as phrase delimiters
      - trailing question marks (arXiv doesn't need them in the query)
      - collapsed whitespace
      - hard length cap
    """
    cleaned = re.sub(r"[*_`#>\\]", " ", query or "")
    # Replace em/en-dashes with simple spaces; arXiv has been observed to 500 on these.
    cleaned = cleaned.replace("—", " ").replace("–", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Strip trailing question marks — search APIs don't need them and they
    # occasionally produce stray empty tokens after URL encoding.
    cleaned = cleaned.rstrip("?")
    return cleaned[:max_chars]


# ─────────────────────────────────────────────────────────────────────────────
# arXiv  —  https://export.arxiv.org/api
# ─────────────────────────────────────────────────────────────────────────────

ARXIV_NS = {"a": "http://www.w3.org/2005/Atom"}
# arXiv answers HTTP 400 to long queries (seen with full planner questions).
ARXIV_MAX_WORDS = 12
ARXIV_MAX_CHARS = 150


async def search_arxiv(query: str, max_results: int = 4) -> list[SearchResult]:
    cleaned = _clean_query(query)
    cleaned = " ".join(cleaned.split()[:ARXIV_MAX_WORDS])[:ARXIV_MAX_CHARS].strip()
    if not cleaned:
        return []
    url = (
        "https://export.arxiv.org/api/query?"
        f"search_query=all:{quote_plus(cleaned)}"
        f"&start=0&max_results={max_results}"
        "&sortBy=relevance&sortOrder=descending"
    )
    try:
        async with _client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
        root = ET.fromstring(resp.text)
        results: list[SearchResult] = []
        for entry in root.findall("a:entry", ARXIV_NS):
            title_el = entry.find("a:title", ARXIV_NS)
            summary_el = entry.find("a:summary", ARXIV_NS)
            id_el = entry.find("a:id", ARXIV_NS)
            if title_el is None or id_el is None:
                continue
            authors = [
                (a.find("a:name", ARXIV_NS).text or "")
                for a in entry.findall("a:author", ARXIV_NS)
                if a.find("a:name", ARXIV_NS) is not None
            ][:3]
            author_str = ", ".join(authors)
            title = _truncate(title_el.text or "", 200)
            abstract = _truncate(summary_el.text if summary_el is not None else "", 3000)
            summary = _truncate(abstract, 400)
            snippet = f"({author_str}) {summary}" if author_str else summary
            # The API returns the whole abstract, so keep it as evidence text.
            results.append(SearchResult(title=title, url=id_el.text or "", snippet=snippet, text=abstract))
        return results
    except Exception as e:
        logger.warning("arXiv search failed for %r: %s", query, e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Wikipedia  —  https://en.wikipedia.org/w/api.php
# ─────────────────────────────────────────────────────────────────────────────


async def search_wikipedia(query: str, max_results: int = 3) -> list[SearchResult]:
    cleaned = _clean_query(query)
    if not cleaned:
        return []
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": cleaned,
        "srlimit": max_results,
        "format": "json",
        "srprop": "snippet",
    }
    try:
        async with _client() as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
        data = resp.json()
        results: list[SearchResult] = []
        for hit in data.get("query", {}).get("search", []):
            title = hit.get("title", "")
            page_url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
            snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))
            results.append(
                SearchResult(title=title, url=page_url, snippet=_truncate(snippet, 350))
            )
        return results
    except Exception as e:
        logger.warning("Wikipedia search failed for %r: %s", query, e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# GitHub  —  https://api.github.com/search/repositories
# shortcut: unauthenticated search is rate limited per IP (GitHub documents 10 requests a
# minute for search), and a 403/429 just returns no results here. upgrade: when the logged
# GitHub zero-result rate from rate limiting passes 10%, send a token from the environment.
# ─────────────────────────────────────────────────────────────────────────────


async def search_github(query: str, max_results: int = 4) -> list[SearchResult]:
    cleaned = _clean_query(query, max_chars=120)
    if not cleaned:
        return []
    url = "https://api.github.com/search/repositories"
    params = {
        "q": cleaned,
        "sort": "stars",
        "order": "desc",
        "per_page": max_results,
    }
    try:
        async with _client(headers={"Accept": "application/vnd.github+json"}) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
        data = resp.json()
        results: list[SearchResult] = []
        for item in data.get("items", [])[:max_results]:
            title = f"{item.get('full_name', '')} ⭐ {item.get('stargazers_count', 0)}"
            description = item.get("description") or ""
            language = item.get("language") or ""
            snippet = f"[{language}] {description}" if language else description
            results.append(
                SearchResult(
                    title=title,
                    url=item.get("html_url", ""),
                    snippet=_truncate(snippet, 350),
                )
            )
        return results
    except Exception as e:
        logger.warning("GitHub search failed for %r: %s", query, e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Hacker News  —  https://hn.algolia.com/api/v1/search
# ─────────────────────────────────────────────────────────────────────────────


async def search_hackernews(query: str, max_results: int = 4) -> list[SearchResult]:
    cleaned = _clean_query(query)
    if not cleaned:
        return []
    url = "https://hn.algolia.com/api/v1/search"
    params = {
        "query": cleaned,
        "hitsPerPage": max_results,
        "tags": "story",
    }
    try:
        async with _client() as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
        data = resp.json()
        results: list[SearchResult] = []
        for hit in data.get("hits", [])[:max_results]:
            title = hit.get("title") or hit.get("story_title") or ""
            link = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            points = hit.get("points", 0)
            comments = hit.get("num_comments", 0)
            snippet = f"{points} points · {comments} comments"
            if hit.get("story_text"):
                snippet += f" — {_truncate(hit['story_text'], 200)}"
            results.append(SearchResult(title=title, url=link, snippet=snippet))
        return results
    except Exception as e:
        logger.warning("HN search failed for %r: %s", query, e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Registry — name → callable
# ─────────────────────────────────────────────────────────────────────────────

SOURCE_REGISTRY = {
    "arxiv": search_arxiv,
    "wikipedia": search_wikipedia,
    "github": search_github,
    "hackernews": search_hackernews,
}


async def search_one(source: str, query: str, max_results: int = 4) -> list[SearchResult]:
    fn = SOURCE_REGISTRY.get(source)
    if fn is None:
        if source != "duckduckgo":
            logger.warning("Unknown source: %s", source)
            return []
        # Lazy import to avoid circular dep
        from app.tools.search import web_search_async

        results = await web_search_async(query, max_results=max_results)
    else:
        results = await fn(query, max_results)
    for result in results:
        result.source = source
    return results


@dataclass
class SearchOutcome:
    """What one source returned for one question."""

    source: str
    query: str  # the query that was sent last
    results: list[SearchResult]
    retried: bool = False  # the first query returned nothing and a shorter one was tried


def shorter_query(query: str) -> str | None:
    """Drop the last keywords for one retry. None when the query is already minimal."""
    words = query.split()
    if len(words) <= 2:
        return None
    return " ".join(words[: max(2, len(words) - 2)])


async def search_with_retry(source: str, query: str, max_results: int = 4) -> SearchOutcome:
    """Search one source. If a keyword query finds nothing, retry once with fewer keywords.

    A long keyword query is an AND of all its words on GitHub and Wikipedia,
    so the last, most specific words are often what empties the result.
    DuckDuckGo gets a sentence and is not retried.
    """
    try:
        results = await search_one(source, query, max_results)
        if results or source == "duckduckgo":
            return SearchOutcome(source, query, results)
        shorter = shorter_query(query)
        if shorter is None:
            return SearchOutcome(source, query, results)
        return SearchOutcome(source, shorter, await search_one(source, shorter, max_results), retried=True)
    except Exception as exc:  # noqa: BLE001 - one failing source must not fail the question
        logger.warning("source %s failed: %s", source, exc)
        return SearchOutcome(source, query, [])


async def search_queries(queries: dict[str, str], max_per_source: int = 4) -> dict[str, SearchOutcome]:
    """Run one query per source in parallel. `queries` maps source -> query."""
    outcomes = await asyncio.gather(
        *[search_with_retry(source, query, max_per_source) for source, query in queries.items()]
    )
    return {outcome.source: outcome for outcome in outcomes}
