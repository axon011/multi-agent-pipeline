"""Search clients against recorded-shape HTTP replies. No request leaves the machine."""
import httpx
import pytest

from app.tools import sources

ARXIV_XML = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2106.09685v2</id>
    <title>LoRA: Low-Rank Adaptation of Large Language Models</title>
    <summary>{abstract}</summary>
    <author><name>Edward Hu</name></author>
  </entry>
</feed>"""


@pytest.fixture
def http(monkeypatch):
    """Install a MockTransport; the handler is set per test via http.handler."""
    seen: list[httpx.Request] = []

    class Box:
        handler = None
        requests = seen

    def dispatch(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return Box.handler(request)

    monkeypatch.setattr(sources, "_TRANSPORT", httpx.MockTransport(dispatch))
    return Box


@pytest.mark.asyncio
async def test_arxiv_query_is_length_guarded_and_keeps_the_full_abstract(http):
    abstract = "We propose LoRA. " * 60  # ~1,000 characters
    http.handler = lambda r: httpx.Response(200, text=ARXIV_XML.format(abstract=abstract))
    long_query = " ".join(f"word{i}" for i in range(40))
    (result,) = await sources.search_arxiv(long_query)
    sent = http.requests[0].url.params["search_query"]
    assert len(sent.removeprefix("all:").split()) == sources.ARXIV_MAX_WORDS
    assert len(result.snippet) < 450 and len(result.text) > 900  # evidence is not cut to 400
    assert result.evidence == result.text


@pytest.mark.asyncio
async def test_empty_keyword_search_is_retried_once_with_fewer_keywords(http):
    def handler(request):
        q = request.url.params["q"]
        items = [{"full_name": "microsoft/LoRA", "html_url": "https://github.com/microsoft/LoRA",
                  "description": "loralib", "language": "Python", "stargazers_count": 1}]
        return httpx.Response(200, json={"items": items if q == "lora low rank" else []})

    http.handler = handler
    outcome = await sources.search_with_retry("github", "lora low rank adaptation implementation", 3)
    assert [r.url.params["q"] for r in http.requests] == [
        "lora low rank adaptation implementation",
        "lora low rank",
    ]
    assert outcome.retried and outcome.query == "lora low rank"
    assert outcome.results[0].source == "github"


@pytest.mark.asyncio
async def test_retry_gives_up_after_one_shorter_query(http):
    http.handler = lambda r: httpx.Response(200, json={"hits": []})
    outcome = await sources.search_with_retry("hackernews", "a b c d e f", 3)
    assert len(http.requests) == 2 and outcome.results == [] and outcome.retried


def test_shorter_query_stops_at_two_words():
    assert sources.shorter_query("one two three four five") == "one two three"
    assert sources.shorter_query("one two three") == "one two"
    assert sources.shorter_query("one two") is None


@pytest.mark.asyncio
async def test_a_failing_source_returns_no_results_instead_of_raising(http):
    http.handler = lambda r: httpx.Response(403, json={"message": "rate limit"})
    outcomes = await sources.search_queries({"github": "lora", "wikipedia": "LoRA"})
    assert outcomes["github"].results == [] and outcomes["wikipedia"].results == []


@pytest.mark.asyncio
async def test_wikipedia_results_are_parsed_and_tagged(http):
    http.handler = lambda r: httpx.Response(200, json={"query": {"search": [
        {"title": "Fine-tuning (deep learning)", "snippet": "<span>LoRA</span> is a technique"}]}})
    (result,) = (await sources.search_queries({"wikipedia": "LoRA"}))["wikipedia"].results
    assert result.snippet == "LoRA is a technique" and result.source == "wikipedia"
    assert result.url.startswith("https://en.wikipedia.org/wiki/Fine-tuning")


def test_web_search_tries_once_more_after_a_failed_call(monkeypatch):
    import ddgs

    from app.tools import search

    attempts = []

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def text(self, query, **kwargs):
            attempts.append(query)
            if len(attempts) == 1:
                raise RuntimeError("engine blocked")
            return [
                {"title": "LoRA", "href": "https://example.org/lora-explained-in-depth", "body": "LoRA is..."},
                {"title": "shop", "href": "https://www.amazon.com/lora", "body": "buy"},
            ]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    results = search.web_search("what is LoRA", max_results=3)
    assert len(attempts) == 2
    assert [r.url for r in results] == ["https://example.org/lora-explained-in-depth"]  # shop link dropped

    attempts.clear()

    class AlwaysDown(FakeDDGS):
        def text(self, query, **kwargs):
            attempts.append(query)
            raise RuntimeError("engine blocked")

    monkeypatch.setattr(ddgs, "DDGS", AlwaysDown)
    assert search.web_search("what is LoRA") == [] and len(attempts) == search.WEB_SEARCH_ATTEMPTS
