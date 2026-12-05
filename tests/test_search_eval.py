"""The search eval's own arithmetic: a wrong metric would put a wrong number in the README."""
import random

import pytest

from app.tools import sources as sources_mod
from app.tools.search import SearchResult
from app.tools.sources import SearchOutcome
from eval import search_eval
from eval.search_eval import evaluate_question, parse_ratings, summarise, to_markdown
from tests.fakes import scripted_llm


def test_parse_ratings_clamps_fills_gaps_and_rejects_prose():
    assert parse_ratings('Here: {"1": 2, "2": 7, "3": -1}', 4) == [2, 2, 0, 0]
    assert parse_ratings("I cannot rate these.", 2) is None
    assert parse_ratings('{"1": "high"}', 1) is None


def _q(sources, results_per_source, ratings, judge_failed=False):
    return {"sources": sources, "results_per_source": results_per_source,
            "rated": [{"rating": r} for r in ratings], "judge_failed": judge_failed}


def test_summarise_computes_each_metric_and_leaves_out_unjudged_questions():
    rows = [
        {"level": "easy", "questions": [
            _q(["duckduckgo", "arxiv"], {"duckduckgo": 3, "arxiv": 0}, [2, 2, 1]),
            _q(["duckduckgo"], {"duckduckgo": 2}, [1, 0]),
        ]},
        {"level": "hard", "questions": [
            _q(["duckduckgo", "wikipedia", "github"], {"duckduckgo": 1}, [0]),
            _q(["duckduckgo"], {"duckduckgo": 3}, [], judge_failed=True),
        ]},
    ]
    summary = summarise(rows)
    easy, hard, overall = summary["easy"], summary["hard"], summary["all"]
    assert (easy["coverage"], easy["useful_per_question"], easy["relevance"]) == (0.5, 1.0, 0.6)
    assert easy["searches_per_question"] == 1.5 and easy["empty_search_share"] == pytest.approx(0.333)
    assert (hard["coverage"], hard["judge_failed"], hard["searches_per_question"]) == (0.0, 1, 2.0)
    assert overall["questions"] == 4 and overall["coverage"] == pytest.approx(0.333)
    assert overall["relevance"] == pytest.approx(6 / 12) and overall["empty_search_share"] == pytest.approx(3 / 7, abs=1e-3)
    assert summarise([])["all"]["coverage"] is None

    text = to_markdown({"date": "d", "commit": "abc", "model": "m"}, summary,
                       [{**r, "topic": "T", "plan_mode": "json"} for r in rows])
    assert "| easy | 1 | 2 | 50% | 1.0 | 0.6 | 1.5 | 33% |" in text and "1 question(s) are left out" in text


@pytest.mark.asyncio
async def test_a_question_is_searched_like_the_pipeline_and_judged_blind(monkeypatch):
    seen = {}

    async def fake_queries(queries, max_per_source=3):
        seen.update(queries)
        page = SearchResult(title="LoRA paper", url="https://arxiv.org/abs/1", snippet="s", source="x")
        return {s: SearchOutcome(s, q, [page] if s in ("duckduckgo", "arxiv") else []) for s, q in queries.items()}

    monkeypatch.setattr(sources_mod, "search_queries", fake_queries)
    monkeypatch.setattr(search_eval, "JUDGE_ATTEMPTS", 2)
    llm = scripted_llm("not json", '{"1": 2}')
    item = {"question": "What accuracy does the LoRA paper report?", "intent": "paper",
            "queries": {"web": "LoRA paper accuracy", "arxiv": "LoRA low-rank adaptation"}}
    out = await evaluate_question(item, "LoRA", llm, cli=False, rng=random.Random(1))
    assert seen["arxiv"] == "LoRA low-rank adaptation" and seen["duckduckgo"] == "LoRA paper accuracy"
    assert [r["rating"] for r in out["rated"]] == [2]  # the same URL from two sources is rated once
    assert out["judge_failed"] is False and len(llm.calls) == 2
    assert "arxiv" not in llm.calls[0].lower().split("results:")[1]  # no source name leaks to the judge
