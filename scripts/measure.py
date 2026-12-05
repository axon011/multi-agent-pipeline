"""Measure a running service end to end: latency, tokens, cost, critic score.

Sends real requests to POST /research/stream (the same path the demo page
uses), reads the final `metrics` event of each run, and writes:

    measurements/<label>-<timestamp>.json   every run
    measurements/<label>-<timestamp>.md     p50/p95 latency, cost/run, quality

Usage:
    python scripts/measure.py --base-url http://localhost:8000 --runs 5 --label local
    python scripts/measure.py --base-url https://<service>.run.app --runs 5 --label cloud

Runs are sequential on purpose: the demo allows few concurrent runs, and
sequential runs give latency numbers without queueing effects. On the
public demo the per-IP rate limit (default 5/hour) caps --runs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile, same definition as app/monitoring.py."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def parse_sse(lines) -> list[tuple[str, dict]]:
    events, event, data = [], "", ""
    for line in lines:
        if line.startswith("event: "):
            event = line[7:].strip()
        elif line.startswith("data: "):
            data += line[6:]
        elif line == "" and event:
            try:
                events.append((event, json.loads(data)))
            except json.JSONDecodeError:
                pass
            event, data = "", ""
    return events


def run_once(client: httpx.Client, base_url: str, topic: str, depth: str, engine: str = "langgraph") -> dict:
    started = time.perf_counter()
    with client.stream(
        "POST",
        f"{base_url}/research/stream",
        json={"topic": topic, "depth": depth, "engine": engine},
        timeout=httpx.Timeout(900.0, connect=30.0),
    ) as r:
        if r.status_code != 200:
            return {"topic": topic, "status": f"http_{r.status_code}", "detail": r.read().decode()[:300]}
        events = parse_sse(r.iter_lines())
    wall = time.perf_counter() - started
    names = [e for e, _ in events]
    metrics = next((d for e, d in events if e == "metrics"), {})
    complete = next((d for e, d in events if e == "complete"), None)
    error = next((d for e, d in events if e == "error"), None)
    return {
        "topic": topic,
        "status": "error" if error else ("ok" if complete else "incomplete"),
        "error": (error or {}).get("message"),
        "wall_s": round(wall, 2),
        "events": names,
        "engine": engine,
        "word_count": (complete or {}).get("word_count"),
        "flags": (complete or {}).get("flags", []),
        "failed_questions": len((complete or {}).get("failed_questions", []) or []),
        "claims": len(((complete or {}).get("critique") or {}).get("verdicts", []) or []),
        "repaired": bool(((complete or {}).get("critique") or {}).get("repaired")),
        "source_count": len((complete or {}).get("sources", []) or []),
        **metrics,
    }


def summarize(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["status"] == "ok"]
    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    cost = [r["cost_usd"] for r in ok if r.get("cost_usd") is not None]
    tok = [r["input_tokens"] + r["output_tokens"] for r in ok if r.get("input_tokens") is not None]
    score = [r["critic_score"] for r in ok if r.get("critic_score") is not None]
    mean = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    return {
        "runs": len(runs),
        "ok": len(ok),
        "errors": len(runs) - len(ok),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "cost_per_run_usd_mean": mean(cost),
        "tokens_per_run_mean": mean(tok),
        "critic_score_mean": mean(score),
    }


def to_markdown(label: str, base_url: str, summary: dict, runs: list[dict], config: dict) -> str:
    f = lambda v, spec: "n/a" if v is None else format(v, spec)  # noqa: E731
    lines = [
        f"# Measurement: {label}",
        "",
        f"- when: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- target: `{base_url}`",
        f"- model: `{config.get('model', '?')}` (backend `{config.get('backend', '?')}`)",
        f"- runs: {summary['runs']} ({summary['ok']} ok, {summary['errors']} failed), sequential",
        "",
        "| metric | value |",
        "|---|---|",
        f"| latency p50 | {f(summary['latency_p50_s'], '.1f')} s |",
        f"| latency p95 | {f(summary['latency_p95_s'], '.1f')} s |",
        f"| cost per run (mean) | ${f(summary['cost_per_run_usd_mean'], '.4f')} |",
        f"| tokens per run (mean) | {f(summary['tokens_per_run_mean'], ',.0f')} |",
        f"| critic grounding score (mean) | {f(summary['critic_score_mean'], '.2f')} |",
        "",
        "| topic | status | latency s | LLM calls | tokens | cost $ | critic |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        tokens = (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
        lines.append(
            f"| {r['topic'][:60]} | {r['status']} | {f(r.get('latency_s'), '.1f')} | "
            f"{r.get('llm_calls', '')} | {tokens:,} | {f(r.get('cost_usd'), '.4f')} | "
            f"{f(r.get('critic_score'), '.2f')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--depth", default="brief", choices=["brief", "detailed"])
    ap.add_argument("--engine", default="langgraph", choices=["langgraph", "crew"])
    ap.add_argument("--label", default="local")
    ap.add_argument("--topics", type=Path, default=ROOT / "eval" / "topics.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "measurements")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    topics = [t["topic"] for t in yaml.safe_load(args.topics.read_text(encoding="utf-8"))["topics"]]
    with httpx.Client() as client:
        config = client.get(f"{base}/config", timeout=30).json()
        args.out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = args.out / f"{args.label}-{stamp}"
        runs = []
        for i in range(args.runs):
            topic = topics[i % len(topics)]
            print(f"[{i + 1}/{args.runs}] {topic}", flush=True)
            result = run_once(client, base, topic, args.depth, args.engine)
            print(f"    -> {result['status']} {result.get('latency_s', '')} s "
                  f"${result.get('cost_usd', '')} critic={result.get('critic_score')}", flush=True)
            runs.append(result)
            # Rewrite after every run: a killed batch keeps what it finished.
            summary = summarize(runs)
            stem.with_suffix(".json").write_text(
                json.dumps({"base_url": base, "config": config, "summary": summary, "runs": runs}, indent=2),
                encoding="utf-8",
            )
            stem.with_suffix(".md").write_text(to_markdown(args.label, base, summary, runs, config), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"wrote {stem}.json and {stem}.md")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
