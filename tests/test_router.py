"""Routing: keyword score, intent prior, their fusion, and the per-source queries."""
from app.tools.router import (
    INTENT_TABLE,
    build_queries,
    explain_routing,
    keywords,
    next_source,
    route,
    route_sources,
)

# The four checks from the keyword-router prototype: three bugs of the old
# regex router and one typo.


def test_plural_keyword_matches_by_stem():
    assert "arxiv" in route_sources("Performance benchmarks: when does asyncio outperform threading?")


def test_a_vs_in_the_topic_does_not_send_every_question_to_github():
    assert "github" not in route_sources(
        "How does the event loop schedule tasks?", "Python asyncio vs threading"
    )


def test_legal_question_skips_code_sources_despite_tools_and_api_in_the_topic():
    sources = route_sources(
        "Which GDPR Article 28 obligations apply to a processor?",
        "documentation tools for a hosted API",
    )
    assert "github" not in sources and "hackernews" not in sources


def test_typo_matches_by_fuzzy_ratio():
    assert "arxiv" in route_sources("How does the transfromer handle long inputs?")


def test_topic_words_alone_are_too_weak_to_pick_a_source():
    # "library" in the topic scores 0.3, under the 1.0 threshold.
    assert "github" not in route_sources("How fast is it?", "a Python library")
    assert "github" in route_sources("Which open source library implements it?", "HNSW")


def test_keyword_only_route_falls_back_to_wikipedia_and_never_exceeds_three():
    assert route_sources("Tell me about penguins") == ["wikipedia", "duckduckgo"]
    busy = route_sources(
        "What is the latest research paper on the best open source library and its history?"
    )
    assert len(busy) <= 3 and busy[-1] == "duckduckgo"


def test_fusion_picks_follow_the_intent_table_when_keywords_are_silent():
    q = "How does it handle long inputs in practice?"
    assert route(q, intent="paper").sources == ["duckduckgo", "arxiv"]  # wikipedia rank 2 = 0.7 < 1.0
    assert route(q, intent="definition").sources == ["duckduckgo", "wikipedia"]
    assert route(q, intent="code").sources == ["duckduckgo", "github"]
    assert route(q, intent="news").sources == ["duckduckgo", "hackernews"]
    assert route(q, intent="docs").sources == ["duckduckgo"]
    assert route(q, intent="regulation").sources == ["duckduckgo"]


def test_fusion_adds_keyword_score_to_the_prior():
    # paper: wikipedia has prior 0.7; "what is" (1.0) lifts it over the threshold.
    routing = route("What is the benchmark accuracy of LoRA?", intent="paper")
    assert routing.mode == "fusion"
    assert routing.sources[0] == "duckduckgo" and set(routing.sources) == {"duckduckgo", "arxiv", "wikipedia"}
    assert routing.scores["arxiv"] > routing.scores["wikipedia"]
    assert "intent paper rank 1" in routing.reasons["arxiv"]
    assert routing.reasons["duckduckgo"] == "always included"


def test_fusion_is_capped_at_three_sources_with_duckduckgo_first():
    routing = route(
        "What is the latest research paper on the best open source library and its history?",
        intent="comparison",
    )
    assert len(routing.sources) == 3 and routing.sources[0] == "duckduckgo"


def test_unknown_or_missing_intent_uses_keywords_alone():
    assert route("What is GraphRAG?", intent=None).mode == "keyword"
    assert route("What is GraphRAG?", intent="opinion").mode == "keyword"
    assert set(INTENT_TABLE) == {
        "paper", "definition", "code", "docs", "how-to", "news", "comparison", "regulation", "cost",
    }


def test_explain_routing_shows_the_reason_per_source():
    routing = route("What is GraphRAG?", intent="definition")
    text = explain_routing("What is GraphRAG?", routing.sources, routing.reasons)
    assert "wikipedia (intent definition rank 1" in text and "duckduckgo (always included)" in text
    assert explain_routing("q", ["arxiv"]) == "arxiv (academic papers)"


def test_keywords_drops_question_words_and_keeps_acronyms():
    assert keywords("1. What is the role of **LoRA** in fine-tuning an LLM?") == "role LoRA fine-tuning LLM"
    assert len(keywords("alpha beta gamma delta epsilon zeta eta theta iota", 7).split()) == 7


def test_build_queries_uses_plan_queries_and_caps_api_length():
    planned = {
        "web": "what does the EU Data Act require from car makers",
        "arxiv": "one two three four five six seven eight nine ten",
        "wikipedia": "EU Data Act",
    }
    q = build_queries("What does the EU Data Act require?", ["duckduckgo", "arxiv", "wikipedia", "github"], planned)
    assert q["duckduckgo"] == planned["web"]
    assert len(q["arxiv"].split()) == 7  # arXiv answers HTTP 400 to long queries
    assert q["wikipedia"] == "EU Data Act"
    assert q["github"] == "EU Data Act require"  # no planned query: keywords built in code, acronym kept


def test_build_queries_in_fallback_sends_the_question_to_duckduckgo_and_keywords_to_apis():
    question = "How do Python decorators work with arguments?"
    q = build_queries(question, ["duckduckgo", "github"], None)
    assert q["duckduckgo"] == question
    assert q["github"] == "Python decorators work arguments"


def test_next_source_walks_the_intent_table_then_keyword_scores():
    assert next_source(["duckduckgo", "arxiv"], "q", None, "paper") == "wikipedia"
    assert next_source(["duckduckgo", "wikipedia"], "Which library implements it?", None, "regulation") == "github"
    assert next_source(["arxiv", "wikipedia", "github", "hackernews", "duckduckgo"], "q", None, None) is None
