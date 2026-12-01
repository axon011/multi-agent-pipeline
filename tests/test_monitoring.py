"""Run records, percentile maths, and the structured log line Cloud Logging reads."""
import json

from app.monitoring import MetricsStore, RunRecord, emit_log, percentile


def test_percentile_nearest_rank():
    vals = [float(v) for v in range(1, 11)]  # 1..10
    assert percentile(vals, 50) == 5
    assert percentile(vals, 95) == 10
    assert percentile([3.0], 95) == 3.0
    assert percentile([], 50) is None


def test_snapshot_ignores_rejected_and_aborted_for_health():
    store = MetricsStore()
    store.add(RunRecord("stream", "langgraph", "ok", 10.0, cost_usd=0.01, critic_score=0.8, input_tokens=100, output_tokens=50))
    store.add(RunRecord("stream", "langgraph", "ok", 30.0, cost_usd=0.03, critic_score=0.6, repaired=True))
    store.add(RunRecord("stream", "langgraph", "error", 5.0))
    store.add(RunRecord("stream", "langgraph", "rejected", 0.0))
    store.add(RunRecord("stream", "langgraph", "aborted", 2.0))
    snap = store.snapshot()
    assert snap["window_runs"] == 3
    assert snap["errors"] == 1
    assert snap["error_rate"] == 1 / 3
    assert snap["rejected"] == 1 and snap["aborted"] == 1
    assert snap["latency_p50_s"] == 10.0 and snap["latency_p95_s"] == 30.0
    assert abs(snap["cost_per_run_usd"] - 0.02) < 1e-9
    assert abs(snap["critic_score_mean"] - 0.7) < 1e-9
    assert snap["repair_rate"] == 0.5
    assert snap["recent"][0]["status"] == "aborted"  # newest first


def test_log_line_has_fields_the_log_based_metrics_extract(capsys):
    """infra/terraform/monitoring.tf filters on these exact jsonPayload keys."""
    emit_log(RunRecord("stream", "langgraph", "error", 12.5, input_tokens=10, output_tokens=5, cost_usd=0.001, critic_score=0.5))
    line = capsys.readouterr().out.strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["event"] == "research_run"
    assert payload["severity"] == "ERROR"
    for key in ("status", "latency_s", "total_tokens", "cost_usd", "critic_score"):
        assert key in payload
    assert payload["total_tokens"] == 15
