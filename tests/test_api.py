"""HTTP-level tests: guards return 429, every run is recorded, SSE ends with metrics.

The pipeline itself is faked so these run offline in CI.
"""
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
import app.routes.research as routes
from app import usage
from app.guards import Guards, GuardSettings
from app.models.schemas import CritiqueReport, ResearchReport
from app.monitoring import MetricsStore


@pytest.fixture
def client(monkeypatch):
    store = MetricsStore()
    monkeypatch.setattr("app.monitoring.store", store)
    monkeypatch.setattr(main_mod, "metrics_store", store)
    g = Guards(GuardSettings(demo_mode=True, rate_limit_per_ip=2, request_token_budget=10_000))
    monkeypatch.setattr(routes, "guards", g)
    monkeypatch.setattr(main_mod, "guards", g)
    c = TestClient(main_mod.app)
    c.store, c.guards = store, g
    return c


def _fake_report(topic: str) -> ResearchReport:
    return ResearchReport(
        topic=topic,
        summary="s",
        key_findings=["f"],
        full_report="A claim [1].",
        word_count=3,
        critique=CritiqueReport(score=0.8),
    )


def test_sync_run_is_recorded_with_tokens_cost_and_quality(client, monkeypatch):
    seen = {}

    async def fake_run(topic, depth, use_opus_planner=False, enable_critic=True):
        seen.update(depth=depth, critic=enable_critic)
        usage.current().add(1000, 200)
        return _fake_report(topic)

    monkeypatch.setattr(routes, "run_pipeline", fake_run)
    r = client.post("/research/", json={"topic": "GraphRAG", "depth": "detailed"})
    assert r.status_code == 200
    assert seen == {"depth": "brief", "critic": True}  # demo clamp applied
    snap = client.get("/metrics").json()
    assert snap["ok"] == 1 and snap["critic_score_mean"] == 0.8
    assert snap["tokens_per_run"] == 1200
    assert snap["daily_budget"]["requests"] == 1
    assert snap["daily_budget"]["spent_usd"] > 0
    assert client.guards.gate.in_flight == 0


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    async def fake_run(topic, depth, **kw):
        return _fake_report(topic)

    monkeypatch.setattr(routes, "run_pipeline", fake_run)
    for _ in range(2):
        assert client.post("/research/", json={"topic": "GraphRAG"}).status_code == 200
    r = client.post("/research/", json={"topic": "GraphRAG"})
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) > 0
    assert client.get("/metrics").json()["rejected"] == 1


def test_pipeline_error_is_counted_and_not_leaked(client, monkeypatch):
    async def boom(*a, **kw):
        raise RuntimeError("upstream said: bad key sk-secret at https://provider.example")

    monkeypatch.setattr(routes, "run_pipeline", boom)
    r = client.post("/research/", json={"topic": "GraphRAG"})
    assert r.status_code == 500
    assert "sk-secret" not in r.text
    snap = client.get("/metrics").json()
    assert snap["errors"] == 1 and snap["error_rate"] == 1.0
    assert all("error" not in run for run in snap["recent"])
    assert client.guards.gate.in_flight == 0


def test_long_topic_rejected_with_422(client):
    r = client.post("/research/", json={"topic": "x" * 500})
    assert r.status_code == 422


async def fake_updates(state):
    usage.current().add(500, 100)
    yield "planner", {"plan": ["What is X?"]}
    yield "writer", {"report": "## Key Findings\n- X is a thing [1]."}
    yield "critic", {"critique": {"score": 0.9, "verdicts": []}}


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        ev = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        out.append((ev, data))
    return out


def test_stream_ends_with_metrics_event_and_records_run(client, monkeypatch):
    seen = []
    monkeypatch.setattr(routes, "engine_updates", lambda engine, state: seen.append(engine) or fake_updates(state))
    r = client.post("/research/stream", json={"topic": "GraphRAG", "engine": "crew"})
    assert r.status_code == 200
    events = _events(r.text)
    names = [e for e, _ in events]
    assert names[0] == "start" and names[-2:] == ["complete", "metrics"]
    assert seen == ["crew"] and events[0][1]["engine"] == "crew"  # demo mode keeps the chosen engine
    metrics = events[-1][1]
    assert metrics["input_tokens"] == 500 and metrics["critic_score"] == 0.9
    snap = client.get("/metrics").json()
    assert snap["ok"] == 1 and snap["recent"][0]["endpoint"] == "stream"
    assert client.guards.gate.in_flight == 0


def test_public_config_exposes_limits(client):
    cfg = client.get("/config").json()
    assert cfg["demo_mode"] is True and cfg["rate_limit_per_ip"] == 2
