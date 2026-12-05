"""LangGraph engine.

    planner ──Send per question──> research_question (xN, in parallel)
                                          │
                                     researcher (merge)
                                          │
                                       writer
                                          │
                                       critic <──────┐
                                          │          │
                               needs_repair? ──> writer_repair
                                          │
                                         END

Each research question is its own node run, so traces and the UI show one
step per question. The critic re-checks after every repair, and
`decide_repair` bounds that loop.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

from langgraph.graph import END, StateGraph
from langgraph.types import Send

from app.agents.critic import critic_step, needs_repair, repair_step
from app.agents.planner import run_planner
from app.agents.researcher import merge_question_results, plan_items, research_question_safely
from app.agents.writer import run_writer, scrape_key_findings, scrape_summary
from app.models.schemas import CritiqueReport, PipelineState, ResearchReport, Source
from app.observability import observe


def fan_out(state: PipelineState) -> list[Send] | str:
    """After the planner: one `research_question` run per planned question."""
    items = plan_items(state)
    if not items:
        return "researcher"
    return [
        Send("research_question", {"item": item, "index": index, "topic": state.get("topic")})
        for index, item in enumerate(items)
    ]


@observe(name="research_question", as_type="agent", capture_input=False, capture_output=False)
async def research_question_node(payload: dict) -> dict:
    """Route, search, read pages, check coverage and answer one question.

    `payload` is what `fan_out` sent, not the whole state. The result is
    appended to `question_results` (a list with an add reducer).
    """
    from app.config import get_llm, worker_uses_cli

    result = await research_question_safely(
        payload["item"], payload["index"], payload.get("topic"), get_llm(temperature=0.4), cli=worker_uses_cli()
    )
    return {"question_results": [result]}


async def merge_research_node(state: PipelineState) -> dict:
    return merge_question_results(state.get("question_results") or [])


def build_graph():
    graph = StateGraph(PipelineState)

    graph.add_node("planner", run_planner)
    graph.add_node("research_question", research_question_node)
    graph.add_node("researcher", merge_research_node)
    graph.add_node("writer", run_writer)
    graph.add_node("critic", critic_step)
    graph.add_node("writer_repair", repair_step)

    graph.set_entry_point("planner")
    graph.add_conditional_edges("planner", fan_out, ["research_question", "researcher"])
    graph.add_edge("research_question", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "critic")
    # The critic decides: end, or repair the flagged sentences and come back
    # for a re-check. `decide_repair` bounds the loop (rounds, token budget,
    # a repair that changed nothing), so it cannot run forever.
    graph.add_conditional_edges("critic", needs_repair, {"repair": "writer_repair", "end": END})
    graph.add_edge("writer_repair", "critic")

    return graph.compile()


COMPILED_GRAPH = build_graph()


async def langgraph_updates(state: PipelineState) -> AsyncIterator[tuple[str, dict]]:
    """The engine as a stream of (node, delta) updates, one per finished node run."""
    async for chunk in COMPILED_GRAPH.astream(state, stream_mode="updates"):
        for node, delta in chunk.items():
            yield node, (delta or {})


def state_to_report(topic: str, final_state: PipelineState) -> ResearchReport:
    report_text = final_state.get("report", "")
    # The writer returns summary and key findings as fields. Scraping the
    # Markdown is only the fallback for a reply that was not structured.
    summary = final_state.get("summary") or scrape_summary(report_text)
    findings = final_state.get("key_findings") or scrape_key_findings(report_text)
    sources_raw = final_state.get("sources", []) or []

    sources = [
        Source(
            title=s.get("title", ""),
            url=s.get("url", ""),
            snippet=s.get("snippet", ""),
            evidence=s.get("evidence", ""),
            source=s.get("source", ""),
        )
        for s in sources_raw
    ]

    critique_dict = final_state.get("critique")
    critique = CritiqueReport.model_validate(critique_dict) if critique_dict else None

    return ResearchReport(
        topic=topic,
        summary=summary,
        key_findings=findings or ["See full report"],
        full_report=report_text,
        sources=sources,
        word_count=len(report_text.split()),
        critique=critique,
        flags=sorted(set(final_state.get("flags") or [])),
        failed_questions=final_state.get("research_failed") or [],
    )


async def run_pipeline(
    topic: str,
    depth: str,
    use_opus_planner: bool = False,
    enable_critic: bool = True,
) -> ResearchReport:
    from app.events import initial_state, run_to_report
    from app.observability import update_current_trace

    @observe(name="run_pipeline.langgraph", as_type="chain", capture_input=False, capture_output=False)
    async def _traced() -> ResearchReport:
        update_current_trace(
            name="research-pipeline",
            input={
                "topic": topic,
                "depth": depth,
                "use_opus_planner": use_opus_planner,
                "enable_critic": enable_critic,
            },
            metadata={"engine": "langgraph"},
            tags=["langgraph", "research"],
        )
        state = initial_state(topic, depth, use_opus_planner, enable_critic)
        report = await run_to_report(langgraph_updates(state), dict(state), topic)
        update_current_trace(
            output={
                "word_count": report.word_count,
                "source_count": len(report.sources),
                "critique_score": report.critique.score if report.critique else None,
            },
        )
        return report

    return await _traced()
