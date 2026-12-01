"""Abuse and cost guards for the public demo.

Four layers, checked in this order before a pipeline run is admitted:

1. Concurrency: at most `MAX_CONCURRENT_RUNS` pipelines in flight.
2. Per-IP rate limit: sliding window, `RATE_LIMIT_PER_IP` runs per
   `RATE_LIMIT_WINDOW_S` seconds.
3. Daily request cap: `DAILY_REQUEST_CAP` admitted runs per UTC day.
4. Daily spend cap: no new runs once `DAILY_SPEND_CAP_USD` has been spent
   today (spend is added when each run finishes, from `app.usage`).
   Both daily counters persist to GCS when BUDGET_STATE_BUCKET is set, so a
   scale-to-zero restart does not hand out a fresh allowance.

Per-request limits (max tokens per LLM call, token budget per request,
topic length, forced brief depth) are applied in `clamp_request` and in
`app.config`.

All guards are off unless `DEMO_MODE=true`, so local development and the
eval harness behave exactly as before.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Protocol

from starlette.requests import Request

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class GuardSettings:
    demo_mode: bool = False
    rate_limit_per_ip: int = 5
    rate_limit_window_s: int = 3600
    daily_request_cap: int = 100
    daily_spend_cap_usd: float = 1.0
    max_concurrent_runs: int = 2
    max_topic_chars: int = 200
    request_token_budget: int = 60_000
    # How many trailing X-Forwarded-For entries were added by proxies we
    # trust. Cloud Run's front end appends the real client IP as the last
    # entry, so 0 = "take the last entry". Anything to its left is
    # client-supplied and spoofable.
    trusted_proxy_hops: int = 0
    # GCS bucket that keeps the daily counters across cold starts. Empty =
    # in memory only (fine locally; in the cloud the caps would reset).
    budget_state_bucket: str = ""

    @classmethod
    def from_env(cls) -> "GuardSettings":
        return cls(
            demo_mode=_env_bool("DEMO_MODE"),
            rate_limit_per_ip=_env_int("RATE_LIMIT_PER_IP", 5),
            rate_limit_window_s=_env_int("RATE_LIMIT_WINDOW_S", 3600),
            daily_request_cap=_env_int("DAILY_REQUEST_CAP", 100),
            daily_spend_cap_usd=_env_float("DAILY_SPEND_CAP_USD", 1.0),
            max_concurrent_runs=_env_int("MAX_CONCURRENT_RUNS", 2),
            max_topic_chars=_env_int("MAX_TOPIC_CHARS", 200),
            request_token_budget=_env_int("REQUEST_TOKEN_BUDGET", 60_000),
            trusted_proxy_hops=_env_int("TRUSTED_PROXY_HOPS", 0),
            budget_state_bucket=os.getenv("BUDGET_STATE_BUCKET", "").strip(),
        )

    def public(self) -> dict:
        """The limits shown to visitors on the demo page."""
        return {
            "demo_mode": self.demo_mode,
            "rate_limit_per_ip": self.rate_limit_per_ip,
            "rate_limit_window_s": self.rate_limit_window_s,
            "daily_request_cap": self.daily_request_cap,
            "max_topic_chars": self.max_topic_chars,
        }


@dataclass(frozen=True)
class Decision:
    ok: bool
    reason: str = ""
    retry_after_s: int = 0


def client_ip(request: Request, trusted_proxy_hops: int = 0) -> str:
    """Best-effort client IP behind Cloud Run's front end."""
    xff = request.headers.get("x-forwarded-for", "")
    hops = [h.strip() for h in xff.split(",") if h.strip()]
    if hops:
        idx = len(hops) - 1 - max(0, trusted_proxy_hops)
        return hops[max(0, idx)]
    return request.client.host if request.client else "unknown"


class SlidingWindowLimiter:
    """N events per window per key. Thread-safe, in-process."""

    def __init__(self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> Decision:
        now = self._clock()
        with self._lock:
            q = self._events.setdefault(key, deque())
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                retry = math.ceil(self.window_s - (now - q[0]))
                return Decision(False, "rate limit: too many runs from your IP, try again later", max(1, retry))
            q.append(now)
            # Keep the dict from growing without bound under many unique IPs.
            if len(self._events) > 10_000:
                for k in [k for k, v in self._events.items() if not v]:
                    del self._events[k]
            return Decision(True)


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _seconds_to_utc_midnight() -> int:
    now = datetime.now(timezone.utc)
    return 86400 - (now.hour * 3600 + now.minute * 60 + now.second)


class BudgetStore(Protocol):
    """Somewhere the daily counters survive a restart."""

    def load(self) -> dict | None: ...

    def save(self, state: dict) -> None: ...


class GcsBudgetStore:
    """Daily counters in one small JSON object in a GCS bucket.

    Cloud Run scales to zero after ~15 idle minutes, which would reset
    in-memory counters and hand out a fresh daily allowance after every
    idle gap. Persisting them closes that hole for the daily caps.
    """

    def __init__(self, bucket: str, blob: str = "guards/daily-budget.json"):
        from google.cloud import storage  # lazy: only needed in the cloud

        self._blob = storage.Client().bucket(bucket).blob(blob)

    def load(self) -> dict | None:
        from google.api_core.exceptions import NotFound

        try:
            return json.loads(self._blob.download_as_text())
        except NotFound:
            return None

    def save(self, state: dict) -> None:
        self._blob.upload_from_string(json.dumps(state), content_type="application/json")


class DailyBudget:
    """Counts admitted runs and dollars spent per UTC day.

    With a `store`, the counters are loaded at start-up and written after
    every change on a single background thread (FIFO, so a slow write can't
    be overtaken by an older one and the request path never waits on I/O).
    """

    def __init__(
        self,
        request_cap: int,
        spend_cap_usd: float,
        day_fn: Callable[[], str] = _utc_day,
        store: BudgetStore | None = None,
    ):
        self.request_cap = request_cap
        self.spend_cap_usd = spend_cap_usd
        self._day_fn = day_fn
        self._day = day_fn()
        self.requests = 0
        self.spent_usd = 0.0
        self._lock = threading.Lock()
        self._store = store
        self._writer = ThreadPoolExecutor(max_workers=1) if store else None
        if store:
            self._restore()

    def _restore(self) -> None:
        try:
            state = self._store.load()
        except Exception:
            # Fail open (start from zero) but loudly: this is a cost guard.
            logger.exception("could not load daily budget state; starting from zero")
            return
        if state and state.get("day") == self._day:
            self.requests = int(state.get("requests", 0))
            self.spent_usd = float(state.get("spent_usd", 0.0))

    def _persist(self) -> None:
        """Queue a write of the current counters. Call with the lock held."""
        if not self._writer:
            return
        state = {"day": self._day, "requests": self.requests, "spent_usd": self.spent_usd}

        def _save() -> None:
            try:
                self._store.save(state)
            except Exception:
                logger.exception("could not save daily budget state")

        self._writer.submit(_save)

    def flush(self, timeout: float = 5.0) -> None:
        """Wait for queued writes (tests, shutdown)."""
        if self._writer:
            self._writer.submit(lambda: None).result(timeout=timeout)

    def _roll(self) -> None:
        today = self._day_fn()
        if today != self._day:
            self._day, self.requests, self.spent_usd = today, 0, 0.0

    def admit(self) -> Decision:
        with self._lock:
            self._roll()
            if self.requests >= self.request_cap:
                return Decision(False, "daily demo request cap reached, back tomorrow (UTC)", _seconds_to_utc_midnight())
            if self.spent_usd >= self.spend_cap_usd:
                return Decision(False, "daily demo spend cap reached, back tomorrow (UTC)", _seconds_to_utc_midnight())
            self.requests += 1
            self._persist()
            return Decision(True)

    def record_spend(self, usd: float) -> None:
        with self._lock:
            self._roll()
            self.spent_usd += max(0.0, usd)
            self._persist()

    def snapshot(self) -> dict:
        with self._lock:
            self._roll()
            return {
                "day_utc": self._day,
                "requests": self.requests,
                "request_cap": self.request_cap,
                "spent_usd": round(self.spent_usd, 4),
                "spend_cap_usd": self.spend_cap_usd,
            }


class ConcurrencyGate:
    """Non-blocking counter: reject instead of queueing when full."""

    def __init__(self, limit: int):
        self.limit = limit
        self.in_flight = 0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self.in_flight >= self.limit:
                return False
            self.in_flight += 1
            return True

    def release(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)


# shortcut: the per-IP limiter and in-flight count live in process memory (reset on
# cold start, per instance); the daily caps persist to GCS but with last-write-wins, so
# they are only correct with one instance. upgrade: if Cloud Run max instances goes
# above 1, move all counters to Memorystore (Redis INCR with a TTL to UTC midnight).
class Guards:
    def __init__(self, settings: GuardSettings | None = None, store: BudgetStore | None = None):
        self.settings = settings or GuardSettings.from_env()
        s = self.settings
        if store is None and s.demo_mode and s.budget_state_bucket:
            try:
                store = GcsBudgetStore(s.budget_state_bucket)
            except Exception:
                logger.exception("GCS budget store unavailable; daily caps reset on cold start")
        self.limiter = SlidingWindowLimiter(s.rate_limit_per_ip, s.rate_limit_window_s)
        self.budget = DailyBudget(s.daily_request_cap, s.daily_spend_cap_usd, store=store)
        self.gate = ConcurrencyGate(s.max_concurrent_runs)

    @property
    def enabled(self) -> bool:
        return self.settings.demo_mode

    def admit(self, ip: str) -> Decision:
        """Admit one run or say why not. On success the caller MUST call release()."""
        if not self.enabled:
            return Decision(True)
        if not self.gate.try_acquire():
            return Decision(False, "demo is busy, try again in a minute", 60)
        for check in (lambda: self.limiter.hit(ip), self.budget.admit):
            d = check()
            if not d.ok:
                self.gate.release()
                return d
        return d

    def release(self, cost_usd: float) -> None:
        if not self.enabled:
            return
        self.budget.record_spend(cost_usd)
        self.gate.release()

    def clamp(self, req):
        """Apply per-request demo limits to a ResearchRequest. Returns a new one.

        Raises ValueError for a topic over the length limit.
        """
        if not self.enabled:
            return req
        if len(req.topic) > self.settings.max_topic_chars:
            raise ValueError(f"topic is longer than {self.settings.max_topic_chars} characters")
        # Brief depth, LangGraph engine (the CrewAI engine only runs on the
        # local Claude CLI), Sonnet-tier planner flag off, critic always on
        # because its score is the live quality signal.
        return req.model_copy(
            update={
                "depth": "brief",
                "engine": "langgraph",
                "use_opus_planner": False,
                "enable_critic": True,
            }
        )

    def token_budget(self) -> int:
        return self.settings.request_token_budget if self.enabled else 0


guards = Guards()
