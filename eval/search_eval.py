"""Held-out search test: does the planner + router + search find useful evidence?

Runs the committed planner, router and source clients on 8 topics that were
not used while designing them, then asks a blind LLM judge to rate every
search result for its question (2 useful evidence, 1 on topic, 0 irrelevant).
The judge sees title and snippet only, shuffled, with no source names.

    python -m eval.search_eval                # all 8 topics
    python -m eval.search_eval --limit 2      # smoke run

Metrics, per level (easy / hard) and overall:
    coverage        share of questions with at least one result rated 2
    useful/question results rated 2, per question
    relevance       sum of ratings / (2 x results rated)
    searches/question   source searches the router asked for, per question
    empty searches  share of those searches that returned nothing

Page reading (app/evidence) is not part of this test: it measures what the
search step returns, the same thing the design-time test measured.
Results are written to measurements/ with the commit they were measured on.
One run per topic, so differences of a few points are noise.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

TOPICS = [
    ("easy", "What is LoRA fine-tuning for large language models?"),
    ("easy", "How do Python decorators work?"),
    ("easy", "Docker containers vs virtual machines"),
    ("easy", "How does HNSW approximate nearest neighbour search work?"),
    ("hard", "What does the EU Data Act require from connected-car manufacturers that share vehicle "
             "data with third-party repair shops and insurers?"),
    ("hard", "Can small language models under 4B parameters match GPT-4-class models on structured "
             "information extraction from invoices, and at what cost per document?"),
    ("hard", "How should a German Mittelstand manufacturer choose a predictive-maintenance vendor "
             "under NIS2 and the Cyber Resilience Act?"),
    ("hard", "What measured evidence exists that AI coding assistants change developer productivity "
             "and code quality in large companies?"),
]

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You rate search results for a research question. For each numbered result, rate: "
     "2 = directly useful evidence for answering the question, 1 = on the topic but not useful "
     "evidence, 0 = irrelevant. Reply with a JSON object mapping result number to rating, "
     'e.g. {{"1": 2, "2": 0}}. JSON only.'),
    ("user", "Question: {question}\n\nResults:\n{results}"),
])
PAUSE_BETWEEN_QUESTIONS_S = 1.5
JUDGE_ATTEMPTS = 2


def parse_ratings(raw: str, count: int) -> list[int] | None:
    """Ratings for results 1..count from the judge's reply, or None if it is not the JSON object.

    A result the judge left out counts as 0; ratings are clamped to 0..2.
    """
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return [max(0, min(2, int(data.get(str(i), 0)))) for i in range(1, count + 1)]
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        return None


async def judge(question: str, results: list, llm, *, cli: bool) -> list[int] | None:
    """Blind ratings for `results`, in the order given. None when the judge could not be read."""
    from app.config import acall

    if not results:
        return []
    body = "\n".join(f"{i}. {r.title}\n   {r.snippet[:300]}" for i, r in enumerate(results, 1))
    for _ in range(JUDGE_ATTEMPTS):
        reply = await acall(JUDGE_PROMPT | llm, {"question": question, "results": body}, cli=cli)
        ratings = parse_ratings(reply.content, len(results))
        if ratings is not None:
            return ratings
    return None


async def evaluate_question(item: dict, topic: str, llm, *, cli: bool, rng: random.Random) -> dict:
    """Route and search one planned question the way the researcher does, then judge the results."""
    from app.tools.router import build_queries, route
    from app.tools.sources import search_queries

    question = item["question"]
    routing = route(question, topic, item.get("intent"))
    queries = build_queries(question, routing.sources, item.get("queries"))
    outcomes = await search_queries(queries)

    pooled, seen = [], set()
    for source in routing.sources:
        for result in outcomes[source].results if source in outcomes else []:
            if result.url and result.url not in seen:  # one page found twice is rated once
                seen.add(result.url)
                pooled.append((source, result))
    rng.shuffle(pooled)  # the judge sees no source order
    ratings = await judge(question, [r for _, r in pooled], llm, cli=cli)
    return {
        "question": question,
        "intent": item.get("intent"),
        "mode": routing.mode,
        "sources": list(routing.sources),
        "queries": {s: outcomes[s].query for s in routing.sources if s in outcomes},
        "results_per_source": {s: len(outcomes[s].results) for s in routing.sources if s in outcomes},
        "rated": [{"source": s, "url": r.url, "rating": x} for (s, r), x in zip(pooled, ratings or [])],
        "judge_failed": ratings is None,
    }


async def evaluate_topic(level: str, topic: str, llm, *, cli: bool, structured: bool, rng: random.Random) -> dict:
    from app.agents.planner import plan_questions

    plan = await plan_questions(topic, "detailed", llm, cli=cli, structured=structured)
    questions = []
    for item in plan.items:
        questions.append(await evaluate_question(item.model_dump(), topic, llm, cli=cli, rng=rng))
        await asyncio.sleep(PAUSE_BETWEEN_QUESTIONS_S)
    return {"level": level, "topic": topic, "plan_mode": plan.mode, "questions": questions}


def summarise(rows: list[dict]) -> dict[str, dict]:
    """Metrics per level and overall. Questions whose judge call failed are left out and counted."""
    out: dict[str, dict] = {}
    for level in ("easy", "hard", "all"):
        questions = [q for row in rows if level in ("all", row["level"]) for q in row["questions"]]
        judged = [q for q in questions if not q.get("judge_failed")]
        ratings = [r["rating"] for q in judged for r in q["rated"]]
        searches = sum(len(q["sources"]) for q in questions)
        empty = sum(1 for q in questions for s in q["sources"] if not q["results_per_source"].get(s))
        n = len(judged)
        out[level] = {
            "topics": sum(1 for row in rows if level in ("all", row["level"])),
            "questions": len(questions),
            "judge_failed": len(questions) - n,
            "coverage": round(sum(1 for q in judged if any(r["rating"] == 2 for r in q["rated"])) / n, 3) if n else None,
            "useful_per_question": round(sum(1 for x in ratings if x == 2) / n, 2) if n else None,
            "relevance": round(sum(ratings) / (2 * len(ratings)), 3) if ratings else None,
            "searches_per_question": round(searches / len(questions), 2) if questions else None,
            "empty_search_share": round(empty / searches, 3) if searches else None,
        }
    return out


def to_markdown(meta: dict, summary: dict[str, dict], rows: list[dict]) -> str:
    def pct(value) -> str:
        return "n/a" if value is None else f"{100 * value:.0f}%"

    lines = [
        f"# Held-out search test, {meta['date']}",
        "",
        f"Commit `{meta['commit']}`, planner and judge model: {meta['model']}, one run per topic.",
        "The judge rates title and snippet of every search result, blind and shuffled "
        "(2 useful evidence, 1 on topic, 0 irrelevant). Page reading is not part of this test.",
        "",
        "| Level | Topics | Questions | Coverage | Useful per question | Relevance | Searches per question | Empty searches |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for level in ("easy", "hard", "all"):
        s = summary[level]
        lines.append(
            f"| {level} | {s['topics']} | {s['questions']} | {pct(s['coverage'])} | {s['useful_per_question']} | "
            f"{s['relevance']} | {s['searches_per_question']} | {pct(s['empty_search_share'])} |"
        )
    failed = summary["all"]["judge_failed"]
    if failed:
        lines += ["", f"{failed} question(s) are left out of coverage, useful and relevance: the judge reply could not be read."]
    lines += ["", "## Per topic", "", "| Level | Topic | Plan | Questions | With useful evidence |", "|---|---|---|---|---|"]
    for row in rows:
        good = sum(1 for q in row["questions"] if any(r["rating"] == 2 for r in q["rated"]))
        lines.append(f"| {row['level']} | {row['topic'][:70]} | {row['plan_mode']} | {len(row['questions'])} | {good} |")
    if meta.get("failed_topics"):
        lines += ["", "Topics that failed and are not in the numbers: " + "; ".join(meta["failed_topics"])]
    return "\n".join(lines) + "\n"


def _commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "app"], capture_output=True, text=True).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


async def main_async(limit: int | None, out_dir: Path, seed: int) -> Path:
    from app.config import get_planner_llm, planner_model_label, planner_uses_cli, use_structured_output

    cli = planner_uses_cli()
    llm = get_planner_llm()
    rng = random.Random(seed)
    rows, failed = [], []
    for level, topic in TOPICS[:limit]:
        print(f"### [{level}] {topic[:80]}", flush=True)
        try:
            rows.append(await evaluate_topic(level, topic, llm, cli=cli, structured=use_structured_output(cli), rng=rng))
        except Exception as exc:  # noqa: BLE001 - one failed topic must not lose the others
            print(f"   FAILED {exc!r}", flush=True)
            failed.append(topic)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "date": stamp,
        "commit": _commit(),
        "model": planner_model_label() + (" (Claude CLI, isolated)" if cli else ""),
        "seed": seed,
        "failed_topics": failed,
    }
    summary = summarise(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"search-eval-{stamp}"
    base.with_suffix(".json").write_text(
        json.dumps({"meta": meta, "summary": summary, "topics": rows}, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    base.with_suffix(".md").write_text(to_markdown(meta, summary, rows), encoding="utf-8")
    print(to_markdown(meta, summary, rows))
    return base.with_suffix(".md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N topics")
    parser.add_argument("--out", type=Path, default=Path("measurements"))
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    asyncio.run(main_async(args.limit, args.out, args.seed))


if __name__ == "__main__":
    main()
