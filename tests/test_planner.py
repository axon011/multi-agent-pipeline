"""Planner parsing: JSON plan, drift repair, retry and the numbered-line fallback."""
import json

import pytest

from app.agents.planner import (
    normalise_item,
    parse_numbered_lines,
    parse_plan_json,
    plan_from_reply,
    plan_questions,
    question_cap,
)
from tests.fakes import scripted_llm


def _item(i: int, **over) -> dict:
    item = {
        "question": f"What does study number {i} measure about GraphRAG?",
        "intent": "paper",
        "entities": ["GraphRAG"],
        "freshness": "any",
        "queries": {
            "web": f"what does study {i} measure about GraphRAG",
            "arxiv": "GraphRAG evaluation benchmark",
            "wikipedia": "GraphRAG",
            "github": "graphrag",
            "hackernews": "GraphRAG",
        },
    }
    item.update(over)
    return item


CHATTY = (
    "Here is a research plan for the topic:\n\n"
    "1. What is GraphRAG and how does it differ from vector RAG?\n"
    "2. Which benchmarks compare GraphRAG with vector RAG?\n"
    "3. What does GraphRAG cost to index a large corpus?\n\n"
    "Let me know if you want more depth."
)


def test_chatty_preamble_reply_gives_exactly_three_questions():
    questions = parse_numbered_lines(CHATTY, cap=3)
    assert len(questions) == 3
    assert questions[0].startswith("What is GraphRAG")
    assert not any("research plan" in q or "Let me know" in q for q in questions)


def test_markdown_heading_and_bold_numbering_are_not_questions():
    raw = (
        "## Research Plan\n"
        "**Research questions:**\n"
        "**1.** What is `GraphRAG`?\n"
        "- 2) How is the **knowledge graph** built from text?\n"
        "---\n"
        "### Notes\n"
    )
    assert parse_numbered_lines(raw, cap=5) == [
        "What is GraphRAG?",
        "How is the knowledge graph built from text?",
    ]


def test_cap_is_three_for_brief_and_five_for_detailed():
    assert question_cap("brief") == 3 and question_cap("detailed") == 5
    raw = json.dumps([_item(i) for i in range(7)])
    assert len(parse_plan_json(raw, question_cap("brief"))) == 3
    assert len(parse_plan_json(raw, question_cap("detailed"))) == 5
    assert len(parse_numbered_lines("\n".join(f"{i}. Question number {i}?" for i in range(1, 9)), 3)) == 3


def test_json_plan_in_a_code_fence_with_prose_around_it():
    raw = "Sure!\n```json\n" + json.dumps([_item(1)]) + "\n```\nHope that helps."
    (question,) = parse_plan_json(raw, 5)
    assert question.intent == "paper"
    assert question.queries["arxiv"] == "GraphRAG evaluation benchmark"


def test_drift_missing_queries_is_kept_with_no_queries():
    item = _item(1)
    del item["queries"]
    (question,) = parse_plan_json(json.dumps([item]), 5)
    assert question.queries == {}  # the router then builds keyword queries itself


def test_drift_list_values_take_the_first_string():
    item = _item(1, queries={"web": ["first sentence", "second"], "arxiv": ["graph rag", "x"]})
    assert normalise_item(item)["queries"] == {"web": "first sentence", "arxiv": "graph rag"}


def test_drift_renamed_key_searches_and_object_list():
    renamed = _item(1)
    renamed["searches"] = renamed.pop("queries")
    assert normalise_item(renamed)["queries"]["wikipedia"] == "GraphRAG"
    as_list = _item(1, queries=[{"source": "duckduckgo", "query": "what is graphrag"},
                                {"source": "arxiv", "query": "graphrag"}])
    assert normalise_item(as_list)["queries"] == {"web": "what is graphrag", "arxiv": "graphrag"}


def test_drift_duplicate_key_keeps_the_first_value():
    raw = (
        '[{"question": "What is GraphRAG in one sentence?", "intent": "definition", "entities": [], '
        '"freshness": "any", "queries": {"web": "what is GraphRAG", "arxiv": "graphrag", '
        '"web": "graphrag overview"}}]'
    )
    (question,) = parse_plan_json(raw, 5)
    assert question.queries["web"] == "what is GraphRAG"


def test_minor_fields_are_trimmed_not_rejected():
    item = _item(1, entities=[f"e{i}" for i in range(9)], intent="How_To", freshness="RECENT",
                 question="Why " + "very " * 60 + "long?")
    fixed = normalise_item(item)
    assert len(fixed["entities"]) == 6 and fixed["intent"] == "how-to" and fixed["freshness"] == "recent"
    assert len(fixed["question"]) <= 180
    assert normalise_item(_item(1, intent="opinion"))["intent"] is None


def test_plan_from_reply_prefers_json_then_numbered_lines():
    assert plan_from_reply(json.dumps([_item(1)]), 3).mode == "json"
    fallback = plan_from_reply(CHATTY, 3)
    assert fallback.mode == "numbered_fallback" and len(fallback.items) == 3
    assert fallback.items[0].intent is None
    assert plan_from_reply("I cannot help with that.", 3) is None


@pytest.mark.asyncio
async def test_plan_questions_retries_once_then_parses():
    llm = scripted_llm("not json at all", json.dumps([_item(i) for i in range(5)]))
    plan = await plan_questions("GraphRAG", "brief", llm, cli=False)
    assert plan.mode == "json_retry" and len(plan.items) == 3
    assert len(llm.calls) == 2
    assert "exactly 3 research questions" in llm.calls[0]


@pytest.mark.asyncio
async def test_plan_questions_falls_back_to_numbered_lines_after_two_bad_replies():
    llm = scripted_llm("{broken", CHATTY)
    plan = await plan_questions("GraphRAG", "brief", llm, cli=False)
    assert plan.mode == "numbered_fallback"
    assert plan.questions == parse_numbered_lines(CHATTY, 3)
    assert len(plan.notes) == 2


@pytest.mark.asyncio
async def test_plan_questions_raises_when_nothing_is_usable():
    llm = scripted_llm("no", "still no")
    with pytest.raises(RuntimeError):
        await plan_questions("GraphRAG", "brief", llm, cli=False)


@pytest.mark.asyncio
async def test_structured_output_is_used_when_offered_and_falls_back_on_error():
    from app.agents.planner import PlanSchema

    class Structured:
        def __init__(self, result=None, error=None):
            self.result, self.error = result, error
            self.replies = [json.dumps([_item(1)])]

        def with_structured_output(self, schema, method=None):
            assert schema is PlanSchema and method == "json_schema"
            from langchain_core.runnables import RunnableLambda

            def _run(_):
                if self.error:
                    raise self.error
                return self.result

            return RunnableLambda(_run)

    ok = Structured(result=PlanSchema(questions=[_item(i) for i in range(4)]))
    plan = await plan_questions("GraphRAG", "brief", ok, cli=False, structured=True)
    assert plan.mode == "structured" and len(plan.items) == 3

    class Failing(Structured):
        pass

    base = scripted_llm(json.dumps([_item(1)]))
    base.with_structured_output = Failing(error=ValueError("400 unsupported")).with_structured_output
    plan = await plan_questions("GraphRAG", "brief", base, cli=False, structured=True)
    assert plan.mode == "json" and "structured output failed" in plan.notes[0]
