"""Abuse and cost guards: rate limit, daily caps, concurrency, clamping, client IP."""
import pytest
from starlette.requests import Request

from app.guards import (
    ConcurrencyGate,
    DailyBudget,
    Guards,
    GuardSettings,
    SlidingWindowLimiter,
    client_ip,
)
from app.models.schemas import ResearchRequest


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_sliding_window_blocks_then_recovers():
    clock = FakeClock()
    lim = SlidingWindowLimiter(limit=2, window_s=60, clock=clock)
    assert lim.hit("1.1.1.1").ok
    assert lim.hit("1.1.1.1").ok
    blocked = lim.hit("1.1.1.1")
    assert not blocked.ok and 1 <= blocked.retry_after_s <= 60
    assert lim.hit("2.2.2.2").ok  # other IPs unaffected
    clock.t += 60
    assert lim.hit("1.1.1.1").ok


def test_daily_budget_request_cap_and_rollover():
    day = ["2026-12-01"]
    b = DailyBudget(request_cap=2, spend_cap_usd=10, day_fn=lambda: day[0])
    assert b.admit().ok and b.admit().ok
    assert not b.admit().ok
    day[0] = "2026-12-02"
    assert b.admit().ok


def test_daily_budget_spend_cap():
    b = DailyBudget(request_cap=100, spend_cap_usd=0.05, day_fn=lambda: "d")
    assert b.admit().ok
    b.record_spend(0.06)
    d = b.admit()
    assert not d.ok and "spend cap" in d.reason


def test_concurrency_gate():
    g = ConcurrencyGate(1)
    assert g.try_acquire()
    assert not g.try_acquire()
    g.release()
    assert g.try_acquire()


def _guards(**kw) -> Guards:
    return Guards(GuardSettings(demo_mode=True, **kw))


def test_guards_disabled_outside_demo_mode():
    g = Guards(GuardSettings(demo_mode=False, rate_limit_per_ip=0))
    assert g.admit("x").ok
    req = ResearchRequest(topic="t" * 500, depth="detailed", engine="crew")
    assert g.clamp(req) is req
    assert g.token_budget() == 0


def test_rejection_releases_concurrency_slot():
    g = _guards(rate_limit_per_ip=1, max_concurrent_runs=1)
    assert g.admit("ip").ok
    g.release(0.0)
    assert not g.admit("ip").ok  # rate limited...
    assert g.gate.in_flight == 0  # ...and the slot was given back
    assert g.admit("other-ip").ok


def test_release_records_spend_and_blocks_next_day_quota():
    g = _guards(daily_spend_cap_usd=0.01, rate_limit_per_ip=100)
    assert g.admit("ip").ok
    g.release(0.02)
    assert not g.admit("ip").ok


def test_clamp_forces_cheap_settings_and_rejects_long_topics():
    g = _guards(max_topic_chars=50)
    req = ResearchRequest(
        topic="GraphRAG", depth="detailed", engine="crew", use_opus_planner=True, enable_critic=False
    )
    out = g.clamp(req)
    assert (out.depth, out.engine, out.use_opus_planner, out.enable_critic) == (
        "brief",
        "crew",  # both engines run on the configured backend, so the choice is kept
        False,
        True,
    )
    with pytest.raises(ValueError):
        g.clamp(ResearchRequest(topic="x" * 51))


def _request(xff: str | None, peer: str = "10.0.0.9") -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff is not None else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


def test_client_ip_takes_rightmost_hop_so_spoofed_prefix_is_ignored():
    assert client_ip(_request("6.6.6.6, 203.0.113.7")) == "203.0.113.7"
    assert client_ip(_request("203.0.113.7")) == "203.0.113.7"
    # Behind one extra trusted proxy (e.g. a load balancer) skip one hop.
    assert client_ip(_request("6.6.6.6, 203.0.113.7, 35.1.1.1"), trusted_proxy_hops=1) == "203.0.113.7"
    assert client_ip(_request(None)) == "10.0.0.9"


class MemoryStore:
    def __init__(self, state=None, fail_load=False):
        self.state, self.fail_load, self.saves = state, fail_load, 0

    def load(self):
        if self.fail_load:
            raise RuntimeError("bucket unreachable")
        return self.state

    def save(self, state):
        self.state, self.saves = dict(state), self.saves + 1


def test_daily_caps_survive_a_cold_start():
    """Scale-to-zero must not hand out a fresh daily allowance."""
    store = MemoryStore()
    b = DailyBudget(request_cap=100, spend_cap_usd=0.05, day_fn=lambda: "2026-12-01", store=store)
    assert b.admit().ok
    b.record_spend(0.06)
    b.flush()
    restarted = DailyBudget(request_cap=100, spend_cap_usd=0.05, day_fn=lambda: "2026-12-01", store=store)
    assert restarted.requests == 1
    assert not restarted.admit().ok  # spend cap still hit after the restart


def test_stale_day_state_is_ignored_and_load_errors_fail_open():
    store = MemoryStore({"day": "2026-11-30", "requests": 99, "spent_usd": 9.0})
    b = DailyBudget(request_cap=100, spend_cap_usd=1, day_fn=lambda: "2026-12-01", store=store)
    assert (b.requests, b.spent_usd) == (0, 0.0)
    broken = DailyBudget(request_cap=1, spend_cap_usd=1, day_fn=lambda: "d", store=MemoryStore(fail_load=True))
    assert broken.admit().ok
