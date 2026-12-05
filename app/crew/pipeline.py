"""CrewAI engine: the same pipeline, with the planner and the writer run as CrewAI agents.

    planner crew -> research per question (shared code) -> writer crew -> critic loop (shared code)

`crew_updates` yields the same `(node, delta)` updates as the LangGraph
engine, so `app.events` turns both into one event stream and the HTTP route
does not know which engine ran.

What CrewAI owns here: the Agent and Task definitions (role, goal, backstory,
expected output) and their execution. What is shared with the LangGraph
engine: the planner's schema prompt and parser, routing, search, page
reading, the writer's reply format and parser, and the critic. Sharing them
keeps the two engines comparable: same inputs, same checks, different
orchestrator.
"""
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator

# Disable CrewAI's outbound telemetry before import: noisy on networks
# that block telemetry.crewai.com, and not needed here.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Crew, Process, Task  # noqa: E402

from app.agents.critic import apply_update, critique_and_repair  # noqa: E402
from app.agents.planner import PLAN_SYSTEM, Plan, plan_from_reply, plan_to_state, question_cap  # noqa: E402
from app.agents.researcher import merge_question_results, plan_items, research_question_safely  # noqa: E402
from app.agents.writer import NO_NOTES_REPORT, WriterResult, result_from_reply, writer_instructions  # noqa: E402
from app.crew.llm import LangChainCrewLLM  # noqa: E402
from app.models.schemas import PipelineState, ResearchReport  # noqa: E402
from app.observability import observe, trace_llm, update_current, update_current_trace  # noqa: E402

logger = logging.getLogger(__name__)

PLAN_ATTEMPTS = 2


def build_planner_crew(llm: LangChainCrewLLM, topic: str, depth: str) -> Crew:
    planner = Agent(
        role="Research Planner",
        goal="Break a topic into specific, answerable research questions with a search query per source",
        backstory=(
            "You are a thorough research planner. You produce tight, answerable questions that cover "
            "different facets of the topic, not broad themes."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    # The description is complete text, not a template: kickoff() gets no
    # inputs, so CrewAI does not try to interpolate the JSON braces.
    plan_task = Task(
        description=PLAN_SYSTEM.format(n=question_cap(depth)) + f"\n\nTopic: {topic}",
        expected_output="A JSON array of research questions with the keys listed above, and nothing else.",
        agent=planner,
    )
    return Crew(agents=[planner], tasks=[plan_task], process=Process.sequential, verbose=False)


def build_writer_crew(llm: LangChainCrewLLM, topic: str, depth: str, notes_text: str) -> Crew:
    writer = Agent(
        role="Technical Writer",
        goal="Turn cited research notes into a structured report without adding facts",
        backstory=(
            "You are a senior technical writer. You keep the [N] citations from the research notes and "
            "never add facts the notes do not contain."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    write_task = Task(
        description=(
            f"{writer_instructions(depth)}\n\nTopic: {topic}\n\nResearch Notes:\n{notes_text}\n\n"
            "Return the JSON object now."
        ),
        expected_output="One JSON object with the keys summary, key_findings, analysis and conclusion.",
        agent=writer,
    )
    return Crew(agents=[writer], tasks=[write_task], process=Process.sequential, verbose=False)


def _raw(result) -> str:
    return str(getattr(result, "raw", result) or "")


async def _kickoff(crew: Crew) -> str:
    # shortcut: CrewAI's kickoff is synchronous, so it runs in a worker thread and a cancelled request
    # does not stop an LLM call already in flight. upgrade: when the crew engine serves public traffic
    # on an HTTP backend, switch to crew.kickoff_async with an async bridge so cancellation propagates.
    return _raw(await asyncio.to_thread(crew.kickoff))


async def crew_plan(topic: str, depth: str, use_opus_planner: bool) -> Plan:
    """Run the planner crew. A reply that cannot be parsed is asked for once more."""
    from app.config import get_planner_llm, planner_model_label

    label = planner_model_label(use_opus_planner)
    cap = question_cap(depth)
    for attempt in range(1, PLAN_ATTEMPTS + 1):
        llm = LangChainCrewLLM(get_planner_llm(use_opus=use_opus_planner), model=label)
        with trace_llm("crew.planner.kickoff", model=label, input={"topic": topic, "depth": depth}):
            raw = await _kickoff(build_planner_crew(llm, topic, depth))
            update_current(output=raw[:2000])
        plan = plan_from_reply(raw, cap)
        if plan is not None:
            if attempt > 1 and plan.mode == "json":
                plan.mode = "json_retry"
            return plan
        logger.warning("crew planner attempt %d produced no usable questions", attempt)
    raise RuntimeError("the planner produced no usable questions")


async def crew_write(topic: str, depth: str, notes: list[str]) -> WriterResult:
    from app.config import get_llm, worker_model_label

    notes_text = "\n\n".join(n for n in notes if n.strip())
    if not notes_text.strip():
        # Nothing was found: do not pay for a call that can only write from memory.
        return WriterResult(NO_NOTES_REPORT, "No evidence was found for this topic.", [], ["no_research_notes"])

    label = worker_model_label()
    llm = LangChainCrewLLM(get_llm(temperature=0.5, role="long"), model=label)
    with trace_llm("crew.writer.kickoff", model=label, input={"topic": topic, "note_count": len(notes)}):
        raw = await _kickoff(build_writer_crew(llm, topic, depth, notes_text))
        update_current(output=raw[:2000])
    return result_from_reply(raw, llm.truncated)


async def crew_updates(state: PipelineState) -> AsyncIterator[tuple[str, dict]]:
    """The engine as a stream of (node, delta) updates, in the LangGraph engine's node names."""
    from app.config import get_llm, worker_uses_cli

    state = dict(state)
    topic, depth = state["topic"], state.get("depth", "detailed")

    plan = await crew_plan(topic, depth, bool(state.get("use_opus_planner")))
    delta = plan_to_state(plan)
    apply_update(state, delta)
    yield "planner", delta

    llm, cli = get_llm(temperature=0.4), worker_uses_cli()
    results = await asyncio.gather(*(
        research_question_safely(item, index, topic, llm, cli=cli)
        for index, item in enumerate(plan_items(state))
    ))
    for result in results:
        yield "research_question", {"question_results": [result]}
    delta = merge_question_results(list(results))
    apply_update(state, delta)
    yield "researcher", delta

    delta = (await crew_write(topic, depth, state.get("research_notes") or [])).to_state()
    apply_update(state, delta)
    yield "writer", delta

    async for node, delta in critique_and_repair(state):
        yield node, delta


@observe(name="run_pipeline.crew", as_type="chain", capture_input=False, capture_output=False)
async def run_crew_pipeline(
    topic: str,
    depth: str,
    use_opus_planner: bool = False,
    enable_critic: bool = True,
) -> ResearchReport:
    """Same contract as `run_pipeline`: swapping the engine changes nothing for the caller."""
    from app.events import initial_state, run_to_report

    update_current_trace(
        name="research-pipeline",
        input={
            "topic": topic,
            "depth": depth,
            "use_opus_planner": use_opus_planner,
            "enable_critic": enable_critic,
        },
        metadata={"engine": "crew"},
        tags=["crewai", "research"],
    )
    state = initial_state(topic, depth, use_opus_planner, enable_critic)
    report = await run_to_report(crew_updates(state), dict(state), topic)
    update_current_trace(
        output={
            "word_count": report.word_count,
            "source_count": len(report.sources),
            "critique_score": report.critique.score if report.critique else None,
        },
    )
    return report
