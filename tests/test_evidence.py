"""Evidence package: fetch rules, extraction, chunking, ranking and per-source escalation.

All HTTP goes through httpx.MockTransport and saved fixtures. Nothing touches the network.
"""
import json
from pathlib import Path

import httpx
import pytest

from app.evidence import chunk as chunk_mod
from app.evidence import fetch as fetch_mod
from app.evidence import gather as gather_mod
from app.evidence.chunk import chunk
from app.evidence.extract import extract
from app.evidence.fetch import Fetcher, FetchResult, PageCache
from app.evidence.rank import bm25_scores, top_passages
from app.tools import sources
from app.tools.search import SearchResult

FIXTURES = Path(__file__).parent / "fixtures"
ARTICLE = (FIXTURES / "article.html").read_bytes()
PDF = (FIXTURES / "paper.pdf").read_bytes()


async def _public(host):
    return ["93.184.216.34"]


def _fetcher(handler, tmp_path=None, resolve=_public) -> Fetcher:
    """A Fetcher over a mock transport. `handler(request)` returns a Response, or None for 404."""
    seen: list[str] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return handler(request) or httpx.Response(404)

    cache = PageCache(tmp_path / "cache.sqlite") if tmp_path else None
    fetcher = Fetcher(cache=cache, transport=httpx.MockTransport(dispatch), resolve=resolve)
    fetcher.seen = seen
    return fetcher


def _site(pages: dict, robots: str | None = None, robots_status: int = 200):
    """A handler serving `pages` by path. Values are zero-argument callables that build a Response."""

    def handler(request: httpx.Request):
        if request.url.path == "/robots.txt":
            return None if robots is None else httpx.Response(robots_status, text=robots)
        make = pages.get(request.url.path)
        return make() if make else None

    return handler


def _html(body: bytes = ARTICLE, **headers) -> httpx.Response:
    return httpx.Response(200, content=body, headers={"content-type": "text/html; charset=utf-8", **headers})


def _status(code: int, **headers):
    return lambda: httpx.Response(code, headers=headers)


# ── fetch ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_fetch_returns_the_page_and_sends_an_honest_user_agent():
    agents = []

    def handler(request):
        agents.append(request.headers["user-agent"])
        return None if request.url.path == "/robots.txt" else _html()

    result = await _fetcher(handler).fetch("https://example.org/lora")
    assert result.ok and result.body == ARTICLE and result.content_type == "text/html"
    assert all("multi-agent-pipeline" in a and "github.com/axon011" in a for a in agents)


@pytest.mark.asyncio
async def test_robots_txt_disallow_is_obeyed_without_requesting_the_page():
    fetcher = _fetcher(_site({"/private/x": _html}, robots="User-agent: *\nDisallow: /private/\n"))
    result = await fetcher.fetch("https://example.org/private/x")
    assert not result.ok and result.reason == "robots"
    assert fetcher.seen == ["https://example.org/robots.txt"]
    allowed = await fetcher.fetch("https://example.org/public")
    assert allowed.reason == "http_404"  # allowed by robots, page just missing
    assert fetcher.seen.count("https://example.org/robots.txt") == 1  # rules cached per host


@pytest.mark.asyncio
async def test_robots_txt_403_or_500_means_stay_out():
    for status in (403, 500):
        fetcher = _fetcher(_site({"/a": _html}, robots="", robots_status=status))
        assert (await fetcher.fetch("https://example.org/a")).reason == "robots"


@pytest.mark.asyncio
async def test_page_over_two_megabytes_is_refused_by_header_and_by_stream():
    big = b"x" * (fetch_mod.MAX_BYTES + 10)

    class Declared(httpx.AsyncBaseTransport):
        """Says 2 MB+ in Content-Length; the body must never be read."""

        async def handle_async_request(self, request):
            if request.url.path == "/robots.txt":
                return httpx.Response(404)

            async def body():
                raise AssertionError("body was read despite the declared size")
                yield b""

            return httpx.Response(200, content=body(), headers={
                "content-type": "text/html", "content-length": str(len(big))})

    declared = await Fetcher(transport=Declared(), resolve=_public).fetch("https://example.org/a")
    assert declared.reason == "too_large"

    async def chunked():
        yield big[: fetch_mod.MAX_BYTES // 2]
        yield big[fetch_mod.MAX_BYTES // 2 :]

    streamed = lambda: httpx.Response(200, content=chunked(), headers={"content-type": "text/html"})  # noqa: E731
    assert (await _fetcher(_site({"/a": streamed})).fetch("https://example.org/a")).reason == "too_large"


@pytest.mark.asyncio
async def test_blocked_and_paywalled_pages_report_their_status():
    fetcher = _fetcher(_site({"/paywall": _status(403), "/img": lambda: httpx.Response(
        200, content=b"\x89PNG", headers={"content-type": "image/png"})}))
    assert (await fetcher.fetch("https://example.org/paywall")).reason == "http_403"
    assert (await fetcher.fetch("https://example.org/img")).reason == "unsupported_type"


@pytest.mark.asyncio
async def test_timeout_is_reported_and_not_cached(tmp_path):
    def handler(request):
        if request.url.path == "/robots.txt":
            return None
        raise httpx.ReadTimeout("slow", request=request)

    fetcher = _fetcher(handler, tmp_path)
    assert (await fetcher.fetch("https://example.org/slow")).reason == "timeout"
    assert fetcher.cache.get("https://example.org/slow") is None


@pytest.mark.asyncio
async def test_private_and_metadata_addresses_are_never_fetched():
    fetcher = _fetcher(_site({"/": _html}))
    for url in ("http://169.254.169.254/computeMetadata/v1/", "http://127.0.0.1:8080/", "http://10.0.0.5/",
                "file:///etc/passwd", "ftp://example.org/x"):
        result = await fetcher.fetch(url)
        assert not result.ok and result.reason in ("blocked_host", "bad_scheme"), url
    assert fetcher.seen == []

    async def resolves_private(host):
        return ["192.168.1.10"]

    internal = _fetcher(_site({"/": _html}), resolve=resolves_private)
    assert (await internal.fetch("https://intranet.example.org/")).reason == "blocked_host"


@pytest.mark.asyncio
async def test_redirect_to_a_private_address_is_blocked():
    pages = {"/go": _status(302, location="http://169.254.169.254/latest/meta-data/")}
    fetcher = _fetcher(_site(pages))
    result = await fetcher.fetch("https://example.org/go")
    assert result.reason == "blocked_host"
    assert not any("169.254" in url for url in fetcher.seen)


@pytest.mark.asyncio
async def test_redirects_are_followed_up_to_the_limit():
    pages = {"/a": _status(301, location="/b"), "/b": _html}
    assert (await _fetcher(_site(pages)).fetch("https://example.org/a")).ok
    loop = {"/a": _status(302, location="/a")}
    assert (await _fetcher(_site(loop)).fetch("https://example.org/a")).reason == "too_many_redirects"


@pytest.mark.asyncio
async def test_second_fetch_within_a_day_comes_from_the_cache(tmp_path, monkeypatch):
    fetcher = _fetcher(_site({"/lora": _html}), tmp_path)
    first = await fetcher.fetch("https://example.org/lora")
    requests_after_first = len(fetcher.seen)
    second = await fetcher.fetch("https://example.org/lora")
    assert first.ok and not first.from_cache
    assert second.ok and second.from_cache and second.body == ARTICLE
    assert len(fetcher.seen) == requests_after_first

    real_time = fetch_mod.time.time
    monkeypatch.setattr(fetch_mod.time, "time", lambda: real_time() + fetch_mod.CACHE_TTL_S + 60)
    third = await fetcher.fetch("https://example.org/lora")
    assert not third.from_cache and len(fetcher.seen) > requests_after_first


def test_cache_drops_the_oldest_rows_over_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod, "CACHE_MAX_ROWS", 3)
    cache = PageCache(tmp_path / "c.sqlite")
    for i in range(5):
        cache.put(FetchResult(f"https://example.org/{i}", True, 200, "text/html", b"x"))
    assert cache.get("https://example.org/0") is None and cache.get("https://example.org/4") is not None


@pytest.mark.asyncio
async def test_at_most_two_requests_in_flight_per_host():
    import asyncio

    active = peak = 0

    class Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            nonlocal active, peak
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return _html()

    fetcher = Fetcher(transport=Slow(), resolve=_public)
    results = await asyncio.gather(*[fetcher.fetch(f"https://example.org/p{i}") for i in range(6)])
    assert all(r.ok for r in results) and peak == fetch_mod.PER_HOST == 2


@pytest.mark.asyncio
async def test_success_rate_is_counted_per_host():
    fetcher = _fetcher(_site({"/ok": _html, "/no": _status(403)}))
    await fetcher.fetch("https://www.example.org/ok")
    await fetcher.fetch("https://example.org/no")
    assert fetcher.stats.snapshot()["example.org"] == {
        "ok": 1, "failed": 1, "success_rate": 0.5, "reasons": {"http_403": 1},
    }


# ── extract ──────────────────────────────────────────────────────────────────


def test_html_extraction_keeps_the_article_and_headings_and_drops_chrome():
    page = extract(ARTICLE, "text/html", "https://example.org/lora")
    assert page.kind == "html" and page.title.startswith("LoRA explained")
    assert "## Why it is cheap" in page.text and "10,000 times" in page.text
    for chrome in ("cookies", "Pricing", "analytics", "newsletter"):
        assert chrome not in page.text


def test_javascript_only_page_is_reported_as_unusable():
    assert extract((FIXTURES / "js_only.html").read_bytes(), "text/html", "https://app.example.org/") is None


def test_readability_fallback_is_used_when_trafilatura_returns_nothing(monkeypatch):
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: None)
    page = extract(ARTICLE, "text/html", "https://example.org/lora")
    assert page is not None and "10,000 times" in page.text and "## Why it is cheap" in page.text
    assert "analytics" not in page.text


def test_pdf_extraction_reads_text_and_marks_section_headings():
    page = extract(PDF, "application/pdf", "https://arxiv.org/pdf/2106.09685")
    assert page.kind == "pdf" and page.title.startswith("LoRA")
    assert "## 1 Introduction" in page.text and "## 2 Results" in page.text
    assert "10,000 times" in page.text
    assert extract(b"%PDF-1.7 broken", "application/pdf") is None  # unreadable PDF is skipped, not raised


# ── chunk + rank ─────────────────────────────────────────────────────────────


def test_passages_keep_url_heading_and_exact_offsets():
    text = extract(ARTICLE, "text/html").text
    passages = chunk(text, "https://example.org/lora")
    assert len(passages) >= 3
    for p in passages:
        assert text[p.start : p.end] == p.text  # offsets point at the passage
        assert p.url == "https://example.org/lora" and len(p.text) <= chunk_mod.MAX_CHARS
        assert not p.text.startswith("#")
    assert {p.heading for p in passages} == {"LoRA explained", "Why it is cheap", "Limits"}


def test_long_paragraph_is_split_at_sentences_near_500_chars():
    sentence = "The adapter stores a low-rank update for one weight matrix of the model. "
    text = "## Details\n\n" + sentence * 30
    passages = chunk(text)
    assert len(passages) >= 4
    assert all(300 <= len(p.text) <= chunk_mod.MAX_CHARS for p in passages[:-1])
    assert all(p.text.rstrip().endswith(".") and p.heading == "Details" for p in passages)


def test_bm25_ranks_the_passage_that_answers_the_question_first():
    passages = chunk(extract(ARTICLE, "text/html").text, "u")
    best = top_passages("How much GPU memory does LoRA save compared to fine-tuning?", passages, k=2)
    assert "GPU memory requirement by 3 times" in best[0].text and len(best) == 2
    assert top_passages("zebra migration serengeti", passages) == []  # no shared term: nothing is kept
    scores = bm25_scores("gpu memory", ["gpu memory memory", "nothing here", "one gpu"])
    assert scores[0] > scores[2] > scores[1] == 0


# ── escalation per source ────────────────────────────────────────────────────


class _Routes(dict):
    pass


@pytest.fixture
def api_routes(monkeypatch):
    routes = _Routes()
    routes.seen = []

    def dispatch(request):
        routes.seen.append(request)
        return routes.get(request.url.host, httpx.Response(404))

    monkeypatch.setattr(sources, "_TRANSPORT", httpx.MockTransport(dispatch))
    return routes


@pytest.mark.asyncio
async def test_wikipedia_excerpt_is_replaced_by_page_passages(api_routes):
    api_routes["en.wikipedia.org"] = httpx.Response(200, json=json.loads((FIXTURES / "wikipedia_extract.json").read_text()))
    result = SearchResult("Hierarchical navigable small world",
                          "https://en.wikipedia.org/wiki/Hierarchical_navigable_small_world",
                          "HNSW algorithm is a graph-based", source="wikipedia")
    await gather_mod.gather_evidence("How is the HNSW graph built in layers?", [result], _fetcher(_site({})))
    assert api_routes.seen[0].url.params["titles"] == "Hierarchical navigable small world"
    assert result.passages[0]["heading"] == "Construction"
    assert "express lanes" in result.evidence and result.evidence != result.snippet
    assert len(result.passages) <= gather_mod.PASSAGES_PER_PAGE


@pytest.mark.asyncio
async def test_github_repo_gets_its_readme_and_keeps_the_description(api_routes):
    api_routes["api.github.com"] = httpx.Response(200, text=(FIXTURES / "readme.md").read_text())
    result = SearchResult("microsoft/LoRA ⭐ 1", "https://github.com/microsoft/LoRA",
                          "[Python] Code for loralib", source="github")
    await gather_mod.gather_evidence("How do I install loralib and mark LoRA parameters trainable?", [result],
                                     _fetcher(_site({})))
    assert api_routes.seen[0].url.path == "/repos/microsoft/LoRA/readme"
    assert result.passages[0]["heading"] == "Repository description"
    assert "pip install loralib" in result.evidence


@pytest.mark.asyncio
async def test_arxiv_pdf_is_read_for_the_top_two_papers_only():
    def pdf():
        return httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})

    fetcher = _fetcher(_site({"/pdf/2106.09685v2": pdf, "/pdf/2.2": pdf, "/pdf/3.3": pdf}))
    papers = [
        SearchResult(f"paper {i}", f"http://arxiv.org/abs/{pid}", "short", source="arxiv", text=f"Abstract {i}.")
        for i, pid in enumerate(["2106.09685v2", "2.2", "3.3"])
    ]
    await gather_mod.gather_evidence("How much does LoRA reduce trainable parameters?", papers, fetcher)
    pdf_requests = [u for u in fetcher.seen if "/pdf/" in u]
    assert pdf_requests == ["https://arxiv.org/pdf/2106.09685v2", "https://arxiv.org/pdf/2.2"]
    assert papers[0].passages[0]["heading"] == "Abstract"
    assert any("10,000 times" in p["text"] for p in papers[0].passages[1:])
    assert papers[2].passages == [] and papers[2].evidence == "Abstract 2."


@pytest.mark.asyncio
async def test_web_hits_are_fetched_for_the_top_three_and_failures_keep_the_snippet():
    pages = {"/1": _html, "/2": _status(403), "/3": lambda: _html((FIXTURES / "js_only.html").read_bytes()),
             "/4": _html}
    fetcher = _fetcher(_site(pages))
    hits = [SearchResult(f"hit {i}", f"https://example.org/{i}", f"snippet {i}", source="duckduckgo")
            for i in range(1, 5)]
    hn = SearchResult("HN story", "https://news.ycombinator.com/item?id=1", "120 points", source="hackernews")
    await gather_mod.gather_evidence("How much GPU memory does LoRA save?", [*hits, hn], fetcher)
    assert "GPU memory requirement by 3 times" in hits[0].evidence
    assert hits[1].evidence == "snippet 2"  # paywalled / blocked
    assert hits[2].evidence == "snippet 3"  # JavaScript-only
    assert hits[3].evidence == "snippet 4" and "https://example.org/4" not in fetcher.seen  # only top 3 are fetched
    assert hn.evidence == "120 points"


@pytest.mark.asyncio
async def test_evidence_shown_to_the_researcher_is_what_is_stored_for_the_critic():
    from app.tools.search import format_results_for_prompt

    fetcher = _fetcher(_site({"/1": _html}))
    hit = SearchResult("hit", "https://example.org/1", "short snippet", source="duckduckgo")
    await gather_mod.gather_evidence("How much GPU memory does LoRA save?", [hit], fetcher)
    prompt = format_results_for_prompt([hit])
    stored = hit.to_dict()["evidence"]
    assert len(stored) > 300
    assert all(line.strip() in prompt for line in stored.splitlines())
