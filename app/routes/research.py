import asyncio
import json
import logging
import os
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app import usage as usage_mod
from app.events import initial_state, start_event, stream_events
from app.graph.pipeline import langgraph_updates, run_pipeline
from app.guards import client_ip, guards
from app.models.schemas import ResearchReport, ResearchRequest
from app.monitoring import RunRecord, record_run
from app.observability import observe

logger = logging.getLogger(__name__)
router = APIRouter()

# One run may not hold a concurrency slot longer than this. A stuck provider
# call or a slow search would otherwise block the slot until the platform
# kills the request.
RUN_DEADLINE_S = float(os.getenv("RUN_DEADLINE_S", "300") or 300)


class RunDeadlineExceeded(RuntimeError):
    """The whole run took longer than RUN_DEADLINE_S."""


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
    if isinstance(e, RunDeadlineExceeded):
        return f"this run took longer than {int(RUN_DEADLINE_S)} seconds and was stopped"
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
            from app.crew.pipeline import run_crew_pipeline as run
        else:
            run = run_pipeline
        try:
            async with asyncio.timeout(RUN_DEADLINE_S):
                report = await run(
                    request.topic,
                    request.depth,
                    use_opus_planner=request.use_opus_planner,
                    enable_critic=request.enable_critic,
                )
        except TimeoutError as e:
            raise RunDeadlineExceeded(f"run exceeded {RUN_DEADLINE_S}s") from e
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


def engine_updates(engine: str, state: dict):
    """The (node, delta) stream of the chosen engine."""
    if engine == "crew":
        from app.crew.pipeline import crew_updates

        return crew_updates(state)
    return langgraph_updates(state)


async def run_events(request: ResearchRequest, outcome: dict):
    """Every event of one run, as (name, data). Both engines go through here.

    The engines only differ in `engine_updates`; `app.events` turns their
    updates into events. This function adds `start`, the deadline and `error`.
    """
    yield start_event(
        request.topic, request.depth, request.engine, request.enable_critic, request.use_opus_planner
    )
    state = initial_state(request.topic, request.depth, request.use_opus_planner, request.enable_critic)
    try:
        try:
            async with asyncio.timeout(RUN_DEADLINE_S):
                async for event, data in stream_events(
                    engine_updates(request.engine, state), dict(state), request.topic
                ):
                    if event == "complete":
                        outcome["report"] = ResearchReport.model_validate(data)
                    yield event, data
        except TimeoutError as e:
            raise RunDeadlineExceeded(f"run exceeded {RUN_DEADLINE_S}s") from e
    except Exception as e:  # noqa: BLE001 - the stream must end with an error event, not a broken connection
        logger.exception("streaming pipeline failed (engine=%s)", request.engine)
        outcome["error"] = repr(e)
        yield "error", {"message": _public_error(e)}


@router.post("/stream")
async def research_stream(request: ResearchRequest, http_request: Request):
    """SSE endpoint: streams each finished step and the final report."""
    request = _admit(http_request, request, "stream")

    async def event_generator(outcome: dict):
        async for event, data in run_events(request, outcome):
            yield _sse(event, data)

    return StreamingResponse(
        _monitored_stream(event_generator, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
