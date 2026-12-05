import json
import logging
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app import usage as usage_mod
from app.graph.pipeline import COMPILED_GRAPH, run_pipeline, state_to_report
from app.guards import client_ip, guards
from app.models.schemas import PipelineState, ResearchReport, ResearchRequest
from app.monitoring import RunRecord, record_run
from app.observability import observe

logger = logging.getLogger(__name__)
router = APIRouter()


def _admit(http_request: Request, request: ResearchRequest, endpoint: str) -> ResearchRequest:
    """Apply demo limits, then concurrency/rate/daily guards. Raises 422 or 429."""
    try:
        request = guards.clamp(request)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    ip = client_ip(http_request, guards.settings.trusted_proxy_hops)
    decision = guards.admit(ip)
    if not decision.ok:
        record_run(
            RunRecord(
                endpoint=endpoint,
                engine=request.engine,
                status="rejected",
                latency_s=0.0,
                error=decision.reason,
            )
        )
        raise HTTPException(
            status_code=429,
            detail=decision.reason,
            headers={"Retry-After": str(decision.retry_after_s)},
        )
    return request


def _public_error(e: Exception) -> str:
    """Error text safe to show a public visitor (no provider URLs or keys)."""
    if isinstance(e, usage_mod.TokenBudgetExceeded):
        return "this run hit the per-request token budget and was stopped"
    if guards.enabled:
        return "the pipeline failed; the error has been logged"
    return str(e)


def _finish(
    endpoint: str,
    request: ResearchRequest,
    usage: usage_mod.RunUsage,
    started: float,
    status: str,
    report: ResearchReport | None = None,
    error: str = "",
) -> RunRecord:
    """Release the guard slot, add the spend, and record the run. Call once per run."""
    critique = report.critique if report else None
    record = RunRecord(
        endpoint=endpoint,
        engine=request.engine,
        status=status,  # type: ignore[arg-type]
        latency_s=time.perf_counter() - started,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        llm_calls=usage.llm_calls,
        cost_usd=usage.cost_usd,
        critic_score=critique.score if critique else None,
        repaired=bool(critique and critique.repaired),
        source_count=len(report.sources) if report else 0,
        word_count=report.word_count if report else 0,
        error=error[:300],
    )
    guards.release(usage.cost_usd)
    record_run(record)
    return record


def _public_metrics(record: RunRecord) -> dict:
    return {
        "latency_s": round(record.latency_s, 2),
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "llm_calls": record.llm_calls,
        "cost_usd": round(record.cost_usd, 5),
        "critic_score": record.critic_score,
    }


@router.post("/", response_model=ResearchReport)
async def research(request: ResearchRequest, http_request: Request):
    """Synchronous endpoint — waits for the full pipeline, returns final report."""
    request = _admit(http_request, request, "sync")
    return await _run_sync(request)


@observe(name="research-request", as_type="chain", capture_input=False, capture_output=False)
async def _run_sync(request: ResearchRequest) -> ResearchReport:
    usage = usage_mod.start_run(guards.token_budget())
    started = time.perf_counter()
    try:
        if request.engine == "crew":
            from app.crew.pipeline import run_crew_pipeline

            report = await run_crew_pipeline(
                request.topic,
                request.depth,
                use_opus_planner=request.use_opus_planner,
                enable_critic=request.enable_critic,
            )
        else:
            report = await run_pipeline(
                request.topic,
                request.depth,
                use_opus_planner=request.use_opus_planner,
                enable_critic=request.enable_critic,
            )
    except Exception as e:
        logger.exception("research pipeline failed")
        _finish("sync", request, usage, started, "error", error=repr(e))
        raise HTTPException(status_code=500, detail=_public_error(e))
    _finish("sync", request, usage, started, "ok", report=report)
    return report


@observe(name="research-request", as_type="chain", capture_input=False, capture_output=False)
async def _monitored_stream(make_events, request: ResearchRequest):
    """Wrap the SSE generator with token accounting, guard release and a run record.

    Emits one extra `metrics` event at the end with the run's latency,
    tokens, cost and critic score.
    """
    usage = usage_mod.start_run(guards.token_budget())
    started = time.perf_counter()
    outcome: dict = {}
    finished = False
    try:
        async for chunk in make_events(outcome):
            yield chunk
        record = _finish(
            "stream",
            request,
            usage,
            started,
            "error" if "error" in outcome else "ok",
            report=outcome.get("report"),
            error=outcome.get("error", ""),
        )
        finished = True
        yield _sse("metrics", _public_metrics(record))
    finally:
        if not finished:
            # The client disconnected (or the server cancelled us) mid-run.
            _finish("stream", request, usage, started, "aborted")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _critique_event(critique: dict) -> dict:
    verdicts = critique.get("verdicts", [])
    return {
        "score": critique.get("score"),
        "status": critique.get("status", "ok"),
        "supported": sum(1 for v in verdicts if v.get("verdict") == "supported"),
        "unsupported": sum(1 for v in verdicts if v.get("verdict") == "unsupported"),
        "total_claims": len(verdicts),
        "repaired": critique.get("repaired", False),
    }


STAGE_LABELS = {
    "planner": "Planning research questions",
    "researcher": "Searching the web and synthesizing findings",
    "writer": "Drafting the final report",
    "critic": "Auditing citations against sources",
    "writer_repair": "Repairing unsupported claims",
}


@router.post("/stream")
async def research_stream(request: ResearchRequest, http_request: Request):
    """SSE endpoint — streams stage transitions and the final report."""
    request = _admit(http_request, request, "stream")
    initial_state: PipelineState = {
        "topic": request.topic,
        "depth": request.depth,
        "plan": [],
        "research_notes": [],
        "sources": [],
        "routing": [],
        "report": "",
        "use_opus_planner": request.use_opus_planner,
        "enable_critic": request.enable_critic,
        "critique_iterations": 0,
    }

    # Map each event type to the node that owns it. critic and writer_repair
    # both write into the 'critique' key, so either node firing emits the
    # critique SSE event.
    OWNER = {
        "plan": "planner",
        "sources": "researcher",
        "research": "researcher",
        "routing": "researcher",
    }
    CRITIQUE_OWNERS = {"critic"}

    async def event_generator(outcome: dict):
        yield _sse(
            "start",
            {
                "topic": request.topic,
                "depth": request.depth,
                "planner_model": "opus" if request.use_opus_planner else "sonnet",
                "engine": request.engine,
                "enable_critic": request.enable_critic,
            },
        )
        merged_state: dict = dict(initial_state)

        # CrewAI engine — emit the same event shapes by orchestrating the
        # phases manually. CrewAI's Crew.kickoff doesn't stream per-node
        # deltas the way LangGraph's astream does, so we run each phase
        # ourselves and yield equivalent stage/plan/sources/routing/research
        # events around it. Keeps the SSE contract identical.
        if request.engine == "crew":
            try:
                import asyncio as _aio

                from app.agents.researcher import arun_researcher
                from app.crew.pipeline import (
                    _build_planner_crew,
                    _build_writer_crew,
                    _parse_plan_output,
                )

                # Phase 1 — Planner
                yield _sse(
                    "stage",
                    {"node": "planner", "label": STAGE_LABELS["planner"]},
                )
                planner_crew = _build_planner_crew(request.use_opus_planner)
                plan_result = await _aio.to_thread(
                    planner_crew.kickoff,
                    {"topic": request.topic, "depth": request.depth},
                )
                plan = _parse_plan_output(
                    getattr(plan_result, "raw", str(plan_result))
                )
                merged_state["plan"] = plan
                yield _sse("plan", {"questions": plan, "count": len(plan)})

                # Phase 2 — shared researcher
                yield _sse(
                    "stage",
                    {"node": "researcher", "label": STAGE_LABELS["researcher"]},
                )
                researched = await arun_researcher(dict(merged_state))
                merged_state.update(researched)
                if merged_state.get("sources"):
                    yield _sse(
                        "sources",
                        {
                            "found": len(merged_state["sources"]),
                            "preview": [
                                {"title": s.get("title", ""), "url": s.get("url", "")}
                                for s in merged_state["sources"][:5]
                            ],
                        },
                    )
                if merged_state.get("routing"):
                    yield _sse("routing", {"per_question": merged_state["routing"]})
                if merged_state.get("research_notes"):
                    yield _sse(
                        "research",
                        {"notes_count": len(merged_state["research_notes"])},
                    )

                # Phase 3 — Writer
                yield _sse(
                    "stage",
                    {"node": "writer", "label": STAGE_LABELS["writer"]},
                )
                notes_text = "\n\n".join(merged_state.get("research_notes", []) or [])
                if not notes_text.strip():
                    merged_state["report"] = "_(research phase returned no notes)_"
                else:
                    writer_crew = _build_writer_crew(request.use_opus_planner)
                    write_result = await _aio.to_thread(
                        writer_crew.kickoff,
                        {"topic": request.topic, "notes": notes_text},
                    )
                    merged_state["report"] = getattr(
                        write_result, "raw", str(write_result)
                    )

                # Phase 4 — Critic and repair loop (shared with the LangGraph engine)
                if request.enable_critic and merged_state.get("report", "").strip():
                    from app.agents.critic import critique_and_repair

                    yield _sse("stage", {"node": "critic", "label": STAGE_LABELS["critic"]})
                    async for node, delta in critique_and_repair(merged_state):
                        if node == "writer_repair":
                            yield _sse("stage", {"node": node, "label": STAGE_LABELS[node]})
                        elif delta.get("critique"):
                            yield _sse("critique", _critique_event(delta["critique"]))

                report = state_to_report(request.topic, merged_state)
                outcome["report"] = report
                yield _sse("complete", report.model_dump())
            except Exception as e:
                logger.exception("crew streaming pipeline failed")
                outcome["error"] = repr(e)
                yield _sse("error", {"message": _public_error(e)})
            return

        try:
            async for chunk in COMPILED_GRAPH.astream(
                initial_state, stream_mode="updates"
            ):
                for node_name, delta in chunk.items():
                    logger.info("LangGraph chunk: node=%s keys=%s", node_name, list((delta or {}).keys()))
                    yield _sse(
                        "stage",
                        {
                            "node": node_name,
                            "label": STAGE_LABELS.get(
                                node_name, node_name.replace("_", " ").title()
                            ),
                        },
                    )

                    if not delta:
                        continue

                    merged_state.update(delta)

                    # Use merged_state since LangGraph's update delta sometimes
                    # omits keys even when the node wrote them.
                    src = merged_state

                    if node_name == OWNER["plan"] and src.get("plan"):
                        yield _sse(
                            "plan",
                            {
                                "questions": src["plan"],
                                "count": len(src["plan"]),
                            },
                        )

                    if node_name == OWNER["sources"] and src.get("sources"):
                        yield _sse(
                            "sources",
                            {
                                "found": len(src["sources"]),
                                "preview": [
                                    {
                                        "title": s.get("title", ""),
                                        "url": s.get("url", ""),
                                    }
                                    for s in src["sources"][:5]
                                ],
                            },
                        )

                    if node_name == OWNER["routing"] and src.get("routing"):
                        yield _sse(
                            "routing",
                            {"per_question": src["routing"]},
                        )

                    if node_name == OWNER["research"] and src.get("research_notes"):
                        yield _sse(
                            "research",
                            {"notes_count": len(src["research_notes"])},
                        )

                    if node_name in CRITIQUE_OWNERS and src.get("critique"):
                        yield _sse("critique", _critique_event(src["critique"]))

            report = state_to_report(request.topic, merged_state)
            outcome["report"] = report
            yield _sse("complete", report.model_dump())

        except Exception as e:
            logger.exception("streaming pipeline failed")
            outcome["error"] = repr(e)
            yield _sse("error", {"message": _public_error(e)})

    return StreamingResponse(
        _monitored_stream(event_generator, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
