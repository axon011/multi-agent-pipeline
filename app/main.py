from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.guards import guards
from app.monitoring import store as metrics_store
from app.observability import LANGFUSE_ENABLED
from app.observability import flush as langfuse_flush
from app.routes import research

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="Multi-Agent Research Pipeline",
    description="LangGraph + CrewAI research pipeline with multi-source routing, "
                "SSE streaming, and Langfuse observability.",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(research.router, prefix="/research", tags=["research"])


@app.on_event("shutdown")
def _flush_observability() -> None:
    """Push any pending Langfuse events before the process exits."""
    if LANGFUSE_ENABLED:
        langfuse_flush()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/monitor", include_in_schema=False)
def monitor_page():
    return FileResponse(STATIC_DIR / "monitor.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def public_config():
    """Demo limits the UI shows to visitors."""
    from app.config import LLM_BACKEND, worker_model_label

    return {
        **guards.settings.public(),
        "model": worker_model_label(),
        "backend": LLM_BACKEND,
        "langfuse": LANGFUSE_ENABLED,
    }


@app.get("/metrics")
def metrics():
    """Recent-window run metrics: latency percentiles, error rate, cost, quality.

    In-process and reset on cold start; Cloud Monitoring keeps the history.
    """
    snapshot = metrics_store.snapshot()
    if guards.enabled:
        # Error text can carry provider details; keep it in the logs only.
        for run in snapshot["recent"]:
            run.pop("error", None)
        snapshot["daily_budget"] = guards.budget.snapshot()
        snapshot["in_flight"] = guards.gate.in_flight
    return snapshot
