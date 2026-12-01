"""The measurement script's SSE parser and summary maths (it feeds README numbers)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "measure", Path(__file__).resolve().parent.parent / "scripts" / "measure.py"
)
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)


def test_parse_sse_reads_events_and_skips_bad_json():
    lines = [
        "event: start", 'data: {"topic": "x"}', "",
        "event: broken", "data: {not json", "",
        "event: metrics", 'data: {"latency_s": 12.5}', "",
    ]
    assert measure.parse_sse(lines) == [("start", {"topic": "x"}), ("metrics", {"latency_s": 12.5})]


def test_summarize_only_counts_ok_runs():
    runs = [
        {"status": "ok", "latency_s": 10.0, "cost_usd": 0.01, "input_tokens": 100, "output_tokens": 50, "critic_score": 0.8},
        {"status": "ok", "latency_s": 20.0, "cost_usd": 0.03, "input_tokens": 300, "output_tokens": 50, "critic_score": None},
        {"status": "error", "latency_s": 1.0, "cost_usd": 5.0},
    ]
    s = measure.summarize(runs)
    assert (s["ok"], s["errors"]) == (2, 1)
    assert (s["latency_p50_s"], s["latency_p95_s"]) == (10.0, 20.0)
    assert abs(s["cost_per_run_usd_mean"] - 0.02) < 1e-9
    assert s["tokens_per_run_mean"] == 250
    assert s["critic_score_mean"] == 0.8
