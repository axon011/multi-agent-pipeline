"""Live run monitoring: one record per pipeline run, three sinks.

1. A structured JSON log line (`"event": "research_run"`) on stdout. Cloud Run
   ships stdout to Cloud Logging as `jsonPayload`; log-based metrics and alert
   policies in `infra/terraform/monitoring.tf` read latency, tokens, cost,
   status and the critic score from it. This is the durable record.
2. An in-process ring buffer behind `GET /metrics` and the `/monitor` page,
   giving p50/p95 latency, error rate, cost per run and mean quality for the
   recent window without a round trip to Cloud Monitoring.
3. Langfuse: the critic score is attached to the request's trace as a
   numeric score (`citation_grounding`), next to token usage and cost.
"""
from __future__ import annotations

import json
import logging
import math
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)

Status = Literal["ok", "error", "rejected", "aborted"]


@dataclass
class RunRecord:
    endpoint: str
    engine: str
    status: Status
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    cost_usd: float = 0.0
    critic_score: float | None = None
    repaired: bool = False
    source_count: int = 0
    word_count: int = 0
    error: str = ""
    ts: float = field(default_factory=time.time)

    def log_payload(self) -> dict:
        payload = asdict(self)
        payload.update(
            {
                "event": "research_run",
                "severity": "ERROR" if self.status == "error" else "INFO",
                "message": f"research_run status={self.status} latency={self.latency_s:.1f}s",
                "total_tokens": self.input_tokens + self.output_tokens,
            }
        )
        return payload


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile on a small list (no numpy dependency)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# shortcut: recent-run window is in process memory and empties on each cold start.
# upgrade: if the /monitor page needs history across restarts, read it from Cloud
# Monitoring (the log-based metrics already hold it) instead of this buffer.
class MetricsStore:
    def __init__(self, maxlen: int = 500):
        self._runs: deque[RunRecord] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.started_at = time.time()

    def add(self, record: RunRecord) -> None:
        with self._lock:
            self._runs.append(record)

    def runs(self) -> list[RunRecord]:
        with self._lock:
            return list(self._runs)

    def snapshot(self, recent: int = 20) -> dict:
        runs = self.runs()
        # Rejected runs never reached the pipeline; aborted ones were cut by
        # the client. Neither says anything about pipeline health.
        attempted = [r for r in runs if r.status in ("ok", "error")]
        ok = [r for r in attempted if r.status == "ok"]
        latencies = [r.latency_s for r in ok]
        costs = [r.cost_usd for r in ok]
        tokens = [float(r.input_tokens + r.output_tokens) for r in ok]
        scores = [r.critic_score for r in ok if r.critic_score is not None]
        return {
            "window_runs": len(attempted),
            "ok": len(ok),
            "errors": len(attempted) - len(ok),
            "rejected": sum(1 for r in runs if r.status == "rejected"),
            "aborted": sum(1 for r in runs if r.status == "aborted"),
            "error_rate": (len(attempted) - len(ok)) / len(attempted) if attempted else None,
            "latency_p50_s": percentile(latencies, 50),
            "latency_p95_s": percentile(latencies, 95),
            "cost_per_run_usd": _mean(costs),
            "tokens_per_run": _mean(tokens),
            "critic_score_mean": _mean(scores),
            "repair_rate": (sum(1 for r in ok if r.repaired) / len(ok)) if ok else None,
            "since": self.started_at,
            "recent": [asdict(r) for r in runs[-recent:]][::-1],
        }


store = MetricsStore()


def emit_log(record: RunRecord) -> None:
    """One JSON line on stdout; Cloud Logging parses it into jsonPayload."""
    try:
        sys.stdout.write(json.dumps(record.log_payload(), default=str) + "\n")
        sys.stdout.flush()
    except Exception as e:  # pragma: no cover - logging must never break a run
        logger.debug("emit_log failed: %s", e)


def record_run(record: RunRecord) -> None:
    store.add(record)
    emit_log(record)
    _langfuse_annotate(record)


def _langfuse_annotate(record: RunRecord) -> None:
    from app.observability import score_current_trace, update_current_span

    update_current_span(
        metadata={
            "status": record.status,
            "latency_s": round(record.latency_s, 2),
            "input_tokens": record.input_tokens,
            "output_tokens": record.output_tokens,
            "llm_calls": record.llm_calls,
            "cost_usd": round(record.cost_usd, 6),
        }
    )
    if record.critic_score is not None:
        score_current_trace(name="citation_grounding", value=float(record.critic_score))
