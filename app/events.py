"""The streaming contract both engines share.

An engine is an async iterator of `(node, delta)` updates: the name of the
step that just finished and what it wrote to the state. LangGraph produces
these natively; the CrewAI engine yields the same shape. This module turns
updates into the events the UI receives, so the two engines cannot drift
apart in what they send.

Events, in order: start, then per finished step a `stage` plus that step's
data (`plan`, `question`, `research_failed`, `sources`, `routing`,
`research`, `critique`), then `complete`. The route adds `error` and `metrics`.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

from app.models.schemas import PipelineState, ResearchReport

STAGE_LABELS = {
    "planner": "Planned the research questions",
    "research_question": "Searched and read sources for one question",
    "researcher": "Merged the findings of all questions",
    "writer": "Drafted the report",
    "critic": "Checked claims against the sources",
    "writer_repair": "Repaired flagged sentences",
}


def initial_state(topic: str, depth: str, use_opus_planner: bool = False, enable_critic: bool = True) -> PipelineState:
    return {
        "topic": topic,
        "depth": depth,
        "plan": [],
        "plan_items": [],
        "question_results": [],
        "research_notes": [],
        "sources": [],
        "routing": [],
        "research_failed": [],
        "report": "",
        "flags": [],
        "use_opus_planner": use_opus_planner,
        "enable_critic": enable_critic,
        "critique_iterations": 0,
    }


def start_event(topic: str, depth: str, engine: str, enable_critic: bool, use_opus_planner: bool) -> tuple[str, dict]:
    from app.config import planner_model_label, worker_model_label

    return "start", {
        "topic": topic,
        "depth": depth,
        "engine": engine,
        "enable_critic": enable_critic,
        "planner_model": planner_model_label(use_opus_planner),
        "worker_model": worker_model_label(),
    }


def critique_event(critique: dict, iterations: int = 0) -> dict:
    verdicts = critique.get("verdicts", [])

    def count(name: str) -> int:
        return sum(1 for v in verdicts if v.get("verdict") == name)

    return {
        "score": critique.get("score"),
        "status": critique.get("status", "ok"),
        "supported": count("supported"),
        "partial": count("partial"),
        "unsupported": count("unsupported"),
        "no_citation": count("no_citation"),
        "total_claims": len(verdicts),
        "settled_in_code": sum(1 for v in verdicts if v.get("method") not in ("judge", "quote_not_found", "unverified")),
        "single_source_findings": sum(1 for v in verdicts if v.get("corroboration") == "single source"),
        "repaired": critique.get("repaired", False),
        "repair_rounds": iterations,
    }


def events_for_update(node: str, delta: dict, state: dict) -> list[tuple[str, dict]]:
    """The events one finished step produces. `state` already includes `delta`."""
    stage: dict = {"node": node, "label": STAGE_LABELS.get(node, node.replace("_", " ").title())}
    events: list[tuple[str, dict]] = [("stage", stage)]

    if node == "planner" and delta.get("plan"):
        events.append(("plan", {
            "questions": delta["plan"],
            "count": len(delta["plan"]),
            "mode": delta.get("plan_mode", ""),
            "intents": [item.get("intent") for item in delta.get("plan_items", [])],
        }))

    if node == "research_question":
        for result in delta.get("question_results", []):
            stage["question"] = result["question"]
            events.append(("question", {"index": result["index"], **result["routing"]}))
            if result.get("failed"):
                events.append(("research_failed", {"question": result["question"], "reason": result["failed"]}))

    if node == "researcher":
        sources = delta.get("sources") or []
        if sources:
            events.append(("sources", {
                "found": len(sources),
                "pages_read": sum(1 for s in sources if s.get("passages")),
                "preview": [{"title": s.get("title", ""), "url": s.get("url", "")} for s in sources[:5]],
            }))
        if delta.get("routing"):
            events.append(("routing", {"per_question": delta["routing"]}))
        events.append(("research", {
            "notes_count": len(delta.get("research_notes") or []),
            "failed_count": len(delta.get("research_failed") or []),
        }))

    if node == "critic" and delta.get("critique"):
        events.append(("critique", critique_event(delta["critique"], state.get("critique_iterations", 0))))

    if delta.get("flags"):
        events.append(("flags", {"flags": delta["flags"]}))
    return events


async def stream_events(updates: AsyncIterator[tuple[str, dict]], state: dict, topic: str) -> AsyncIterator[tuple[str, dict]]:
    """Fold engine updates into `state` and yield the UI events, ending with `complete`."""
    from app.agents.critic import apply_update
    from app.graph.pipeline import state_to_report

    async for node, delta in updates:
        apply_update(state, delta)
        for event in events_for_update(node, delta or {}, state):
            yield event
    yield "complete", state_to_report(topic, state).model_dump()


async def run_to_report(updates: AsyncIterator[tuple[str, dict]], state: dict, topic: str) -> ResearchReport:
    """Drain an engine without streaming and return the final report."""
    report: dict = {}
    async for event, data in stream_events(updates, state, topic):
        if event == "complete":
            report = data
    return ResearchReport.model_validate(report)
