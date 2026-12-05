"""Researcher: what the LLM is shown, when it is skipped, and citation numbering."""
import re

import pytest

from app.agents import researcher
from app.agents.critic import extract_claims
from app.tools.search import SearchResult
from app.tools.sources import SearchOutcome
from tests.fakes import scripted_llm


def _result(name: str, source: str = "duckduckgo", snippet: str | None = None) -> SearchResult:
    return SearchResult(
        title=name,
        url=f"https://example.org/{name}",
        snippet=snippet or f"snippet {name} about GraphRAG",
        source=source,
    )


def _patch_search(monkeypatch, by_source: dict[str, list[SearchResult]], calls: list | None = None):
    async def fake_queries(queries, max_per_source=3):
        if calls is not None:
            calls.append(dict(queries))
        return {s: SearchOutcome(s, q, by_source.get(s, [])) for s, q in queries.items()}

    async def fake_retry(source, query, max_results=3):
        if calls is not None:
            calls.append({source: query})
        return SearchOutcome(source, query, by_source.get(source, []))

    async def no_pages(question, results):
        return None

    monkeypatch.setattr(researcher, "search_queries", fake_queries)
    monkeypatch.setattr(researcher, "search_with_retry", fake_retry)
    monkeypatch.setattr(researcher, "_read_pages", no_pages)


def test_renumber_citations_maps_local_to_global():
    text = "Alpha [1]. Beta [2][1]. Gamma [3]."
    assert researcher._renumber_citations(text, {1: 4, 2: 5, 3: 6}) == (
        "Alpha [4]. Beta [5][4]. Gamma [6]."
    )


def test_renumber_citations_drops_markers_with_no_source():
    # [7] was never shown to the LLM, so there is no source to resolve it to.
    assert researcher._renumber_citations("Claim [1] and [7].", {1: 2}) == "Claim [2] and."


@pytest.mark.asyncio
async def test_zero_results_skips_the_llm_call_and_reports_the_question(monkeypatch):
    _patch_search(monkeypatch, {})
    llm = scripted_llm()  # any call would raise
    result = await researcher.research_question(
        {"question": "What is GraphRAG?", "intent": "docs"}, 0, "GraphRAG", llm, cli=False
    )
    assert llm.calls == []
    assert result["routing"]["skipped"] == "no_results"
    assert result["failed"].startswith("no search results")
    merged = researcher.merge_question_results([result])
    assert merged["research_notes"] == [] and merged["sources"] == []
    assert merged["research_failed"] == [{"question": "What is GraphRAG?", "reason": result["failed"]}]


@pytest.mark.asyncio
async def test_sources_hold_only_what_the_llm_was_shown(monkeypatch):
    # 3 sources x 4 results = 12 found; the LLM is shown 8.
    by_source = {
        s: [_result(f"{s}-{i}", s) for i in range(4)] for s in ("duckduckgo", "arxiv", "wikipedia")
    }
    _patch_search(monkeypatch, by_source)
    llm = scripted_llm("Answer [1] and [8].")
    result = await researcher.research_question(
        {"question": "What is the benchmark accuracy of GraphRAG?", "intent": "paper",
         "entities": ["GraphRAG"]},
        0, None, llm, cli=False,
    )
    assert len(result["sources"]) == researcher.MAX_CONTEXT_RESULTS == 8
    shown_titles = re.findall(r"^\[\d+\] (\S+)", llm.calls[0], flags=re.M)
    assert shown_titles == [s["title"] for s in result["sources"]]
    # round robin: every source is represented among the 8
    assert {s["source"] for s in result["sources"]} == {"duckduckgo", "arxiv", "wikipedia"}
    assert len(researcher.merge_question_results([result])["sources"]) == 8


@pytest.mark.asyncio
async def test_each_source_gets_its_own_query_form(monkeypatch):
    calls: list = []
    _patch_search(monkeypatch, {"duckduckgo": [_result("a"), _result("b")]}, calls)
    item = {
        "question": "How is LoRA applied to attention layers?",
        "intent": "paper",
        "entities": ["snippet"],
        "queries": {"web": "how is LoRA applied to attention layers", "arxiv": "LoRA attention low rank"},
    }
    result = await researcher.research_question(item, 0, None, scripted_llm("ok [1]"), cli=False)
    assert calls[0] == {
        "duckduckgo": "how is LoRA applied to attention layers",
        "arxiv": "LoRA attention low rank",
    }
    assert result["routing"]["queries"]["arxiv"] == "LoRA attention low rank"
    assert "intent paper rank 1" in result["routing"]["reasons"]["arxiv"]


@pytest.mark.asyncio
async def test_thin_evidence_widens_to_the_next_source_once(monkeypatch):
    calls: list = []
    by_source = {
        "duckduckgo": [_result("ddg-1", snippet="nothing relevant here")],
        "wikipedia": [_result("wiki-1", "wikipedia", "LoRA is a low-rank adaptation method"),
                      _result("wiki-2", "wikipedia", "LoRA adapters are small")],
    }
    _patch_search(monkeypatch, by_source, calls)
    item = {"question": "How does LoRA reduce trainable parameters?", "intent": "paper", "entities": ["LoRA"]}
    result = await researcher.research_question(item, 0, None, scripted_llm("ok [1][2]"), cli=False)
    # paper routes to duckduckgo + arxiv; arxiv is empty, so the table's next source is wikipedia
    assert result["routing"]["widened_to"] == "wikipedia"
    assert calls[1] == {"wikipedia": "LoRA reduce trainable parameters"}
    assert len(calls) == 2  # widened once, not repeatedly
    assert [s["title"] for s in result["sources"]] == ["ddg-1", "wiki-1", "wiki-2"]
    assert "coverage check" in result["routing"]["reasons"]["wikipedia"]


@pytest.mark.asyncio
async def test_enough_entity_passages_means_no_widening(monkeypatch):
    calls: list = []
    _patch_search(monkeypatch, {"duckduckgo": [_result("a"), _result("b")]}, calls)
    item = {"question": "What is GraphRAG used for?", "intent": "docs", "entities": ["GraphRAG"]}
    result = await researcher.research_question(item, 0, None, scripted_llm("ok [1]"), cli=False)
    assert result["routing"]["widened_to"] is None and len(calls) == 1


@pytest.mark.asyncio
async def test_a_failing_question_becomes_a_research_failed_entry(monkeypatch):
    _patch_search(monkeypatch, {"duckduckgo": [_result("a"), _result("b")]})

    def boom(_):
        raise RuntimeError("provider 500")

    result = await researcher.research_question_safely(
        {"question": "What is GraphRAG?", "entities": ["GraphRAG"]}, 2, None, scripted_llm(boom), cli=False
    )
    assert result["failed"] == "RuntimeError: provider 500"
    assert researcher.merge_question_results([result])["research_failed"][0]["question"] == "What is GraphRAG?"


@pytest.mark.asyncio
async def test_budget_exhaustion_is_not_swallowed_as_a_failed_question(monkeypatch):
    from app.usage import TokenBudgetExceeded

    _patch_search(monkeypatch, {"duckduckgo": [_result("a"), _result("b")]})

    def over_budget(_):
        raise TokenBudgetExceeded("budget")

    with pytest.raises(TokenBudgetExceeded):
        await researcher.research_question_safely(
            {"question": "What is GraphRAG?", "entities": ["GraphRAG"]}, 0, None,
            scripted_llm(over_budget), cli=False,
        )


def test_citations_resolve_to_the_source_the_llm_actually_saw():
    def _q(index, question, note, names):
        return {
            "index": index, "question": question, "note": note, "failed": None,
            "sources": [_result(n).to_dict() for n in names],
            "routing": {"question": question},
        }

    # q2 shares one URL with q1 (dedup) and has one new result. Given out of order.
    merged = researcher.merge_question_results([
        _q(1, "second", "**second**\nFact from q1-b [1]. Fact from q2-c [2].", ["q1-b", "q2-c"]),
        _q(0, "first", "**first**\nFact from q1-a [1]. Fact from q1-b [2].", ["q1-a", "q1-b"]),
    ])
    sources = merged["sources"]
    assert [s["title"] for s in sources] == ["q1-a", "q1-b", "q2-c"]
    assert [r["question"] for r in merged["routing"]] == ["first", "second"]

    # Every "Fact from X [N]" must point at the source titled X.
    report = "\n".join(merged["research_notes"])
    cited = [c for c in extract_claims(report) if c.indices]
    assert len(cited) == 4
    for claim in cited:
        expected_title = re.search(r"Fact from (\S+)", claim.text).group(1)
        assert [sources[i - 1]["title"] for i in claim.indices] == [expected_title], claim.text
