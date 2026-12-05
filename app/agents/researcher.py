"""Researcher: answer one planned question from searched evidence.

Per question (`research_question`):
  route -> one query per source -> search (one retry with fewer keywords)
  -> keep the results the LLM will see -> read their pages (app.evidence)
  -> coverage check, widening to one more source when evidence is thin
  -> one LLM call that writes a short cited answer.

A question with no results makes no LLM call. `merge_question_results`
then merges all questions into one source list and renumbers each note's
[N] markers to match it.
"""
from __future__ import annotations

import asyncio
import logging
import re

from langchain_core.prompts import ChatPromptTemplate

from app.config import worker_model_label
from app.models.schemas import PipelineState
from app.observability import observe, trace_llm, update_current
from app.tools.router import build_queries, explain_routing, keywords, next_source, route
from app.tools.search import SearchResult, format_results_for_prompt
from app.tools.sources import SearchOutcome, search_queries, search_with_retry

logger = logging.getLogger(__name__)

RESEARCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a thorough researcher. Answer the question using ONLY the numbered "
        "sources provided. Cite every factual sentence as [1], [2], etc., matching "
        "the numbered sources. Copy numbers, dates and names exactly as the sources "
        "state them. If the sources do not answer part of the question, say so "
        "instead of filling the gap from memory."
    ),
    (
        "user",
        "Question: {question}\n\n"
        "Sources:\n{search_context}\n\n"
        "Write a focused 3-5 sentence answer with inline [1], [2] citations."
    ),
])


# How many results each question's LLM synthesis sees. The prompt numbers
# them [1]..[N], so this also bounds the local citation range.
MAX_CONTEXT_RESULTS = 8
MAX_PER_SOURCE = 3
# Coverage check: fewer passages than this that mention the question's
# entities means the evidence is thin, and one more source is tried.
MIN_ENTITY_PASSAGES = 2

_CITATION_RE = re.compile(r"(\s*)\[(\d+)\]")


def _strip_numbering(line: str) -> str:
    return re.sub(r"^\s*[\d]+[\.\)]\s*", "", line).strip()


def _renumber_citations(text: str, mapping: dict[int, int]) -> str:
    """Rewrite per-question [N] markers to indices in the merged source list.

    Each question's synthesis cites its own results from [1], but the Writer
    and Critic resolve [N] against state["sources"], which merges and dedupes
    every question's results. Markers with no mapping (the LLM cited a number
    it was never shown) are dropped rather than left pointing at an unrelated
    source.
    """

    def _sub(match: re.Match) -> str:
        global_idx = mapping.get(int(match.group(2)))
        if global_idx is None:
            return ""
        return f"{match.group(1)}[{global_idx}]"

    return _CITATION_RE.sub(_sub, text)


def _round_robin(outcomes: dict[str, SearchOutcome], order: list[str]) -> list[SearchResult]:
    """Interleave the sources' results (first of each, then second of each), deduped by URL.

    The LLM only sees the first MAX_CONTEXT_RESULTS, so a plain concatenation
    would let the first source crowd out the last one.
    """
    flat: list[SearchResult] = []
    seen: set[str] = set()
    for rank in range(MAX_PER_SOURCE + 1):
        for source in order:
            results = outcomes[source].results if source in outcomes else []
            if rank < len(results) and results[rank].url and results[rank].url not in seen:
                seen.add(results[rank].url)
                flat.append(results[rank])
    return flat


def entity_passages(results: list[SearchResult], entities: list[str]) -> int:
    """How many evidence passages mention at least one of the entities."""
    needles = [e.lower() for e in entities if e.strip()]
    if not needles:
        return MIN_ENTITY_PASSAGES  # nothing to check against: do not widen
    count = 0
    for result in results:
        texts = [p["text"] for p in result.passages] or [result.evidence]
        count += sum(1 for text in texts if any(n in text.lower() for n in needles))
    return count


async def _read_pages(question: str, results: list[SearchResult]) -> None:
    """Replace snippets with page passages where the page can be read (app.evidence)."""
    try:
        from app.evidence import gather_evidence
    except ImportError:  # the evidence package is optional at import time
        return
    await gather_evidence(question, results)


async def research_question(item: dict, index: int, topic: str | None, llm, *, cli: bool) -> dict:
    """Research one planned question. Returns a QuestionResult dict:

    {"index", "question", "note", "sources": [shown result dicts], "routing": {...}, "failed": reason|None}

    `sources` holds only what the LLM was shown, in the order it was numbered.
    """
    from app.config import acall

    question = _strip_numbering(item["question"])
    intent = item.get("intent")
    entities = item.get("entities") or keywords(question, 3).split()

    routing = route(question, topic, intent)
    queries = build_queries(question, routing.sources, item.get("queries"))
    outcomes = await search_queries(queries, max_per_source=MAX_PER_SOURCE)
    shown = _round_robin(outcomes, routing.sources)[:MAX_CONTEXT_RESULTS]
    await _read_pages(question, shown)

    sources_used = list(routing.sources)
    reasons = dict(routing.reasons)
    widened: str | None = None
    if entity_passages(shown, entities) < MIN_ENTITY_PASSAGES:
        extra_source = next_source(sources_used, question, topic, intent)
        if extra_source:
            widened = extra_source
            extra_query = build_queries(question, [extra_source], item.get("queries"))[extra_source]
            outcome = await search_with_retry(extra_source, extra_query, MAX_PER_SOURCE)
            outcomes[extra_source] = outcome
            queries[extra_source] = outcome.query
            sources_used.append(extra_source)
            reasons[extra_source] = (
                f"coverage check: under {MIN_ENTITY_PASSAGES} passages mention "
                + ", ".join(entities[:3])
            )
            known = {r.url for r in shown}
            extra = [r for r in outcome.results if r.url and r.url not in known]
            await _read_pages(question, extra)
            shown = shown[: MAX_CONTEXT_RESULTS - len(extra)] + extra

    routing_entry = {
        "question": question,
        "intent": intent,
        "mode": routing.mode,
        "sources": sources_used,
        "reasons": reasons,
        "queries": {s: outcomes[s].query for s in sources_used if s in outcomes},
        "results": {s: len(outcomes[s].results) for s in sources_used if s in outcomes},
        "retried": [s for s in sources_used if s in outcomes and outcomes[s].retried],
        "widened_to": widened,
        "found": len(shown),
        "pages_read": sum(1 for r in shown if r.passages),
    }
    result = {"index": index, "question": question, "note": "", "sources": [], "routing": routing_entry, "failed": None}

    if not shown:
        # No evidence: an LLM answer here would be written from memory alone.
        routing_entry["skipped"] = "no_results"
        result["failed"] = "no search results from " + ", ".join(sources_used)
        return result

    chain = RESEARCH_PROMPT | llm
    payload = {"question": question, "search_context": format_results_for_prompt(shown)}
    with trace_llm(
        "researcher.synthesize",
        model=worker_model_label(),
        input={"question": question, "sources_used": sources_used},
        metadata={"num_results": len(shown), "routing": sources_used},
    ):
        response = await acall(chain, payload, cli=cli)
        update_current(output=response.content)

    result["note"] = (
        f"**{question}**\n_Sources: {explain_routing(question, sources_used, reasons)}_\n{response.content}"
    )
    result["sources"] = [r.to_dict() for r in shown]
    return result


async def research_question_safely(item: dict, index: int, topic: str | None, llm, *, cli: bool) -> dict:
    """`research_question`, with a failure turned into a result the UI can show."""
    from app.usage import TokenBudgetExceeded

    try:
        return await research_question(item, index, topic, llm, cli=cli)
    except (TokenBudgetExceeded, asyncio.CancelledError):
        raise  # the run is over, not just this question
    except Exception as exc:  # noqa: BLE001
        logger.exception("research failed for question %r", item.get("question"))
        question = _strip_numbering(str(item.get("question", "")))
        return {
            "index": index,
            "question": question,
            "note": "",
            "sources": [],
            "routing": {"question": question, "sources": [], "found": 0, "skipped": "error"},
            "failed": f"{type(exc).__name__}: {exc}"[:200],
        }


def merge_question_results(results: list[dict]) -> dict:
    """Merge per-question results into the state the writer and critic read.

    Builds one deduped source list from the sources each question's LLM was
    shown (and nothing else), and renumbers every note's local [N] to the
    position in that list.
    """
    notes: list[str] = []
    all_sources: list[dict] = []
    global_index: dict[str, int] = {}  # URL -> 1-based position in all_sources
    routing_log: list[dict] = []
    failed: list[dict] = []

    for result in sorted(results, key=lambda r: r["index"]):
        routing_log.append(result["routing"])
        if result.get("failed"):
            failed.append({"question": result["question"], "reason": result["failed"]})
            continue
        local_to_global: dict[int, int] = {}
        for local, source in enumerate(result["sources"], 1):
            url = source.get("url")
            if not url:
                continue
            if url not in global_index:
                all_sources.append(source)
                global_index[url] = len(all_sources)
            local_to_global[local] = global_index[url]
        notes.append(_renumber_citations(result["note"], local_to_global))

    return {
        "research_notes": notes,
        "sources": all_sources,
        "routing": routing_log,
        "research_failed": failed,
    }


def plan_items(state: PipelineState) -> list[dict]:
    """The planned questions as dicts, whichever way the plan was produced."""
    items = state.get("plan_items") or [{"question": q} for q in state.get("plan", [])]
    return [item for item in items if str(item.get("question", "")).strip()]


@observe(name="researcher", as_type="agent", capture_input=False, capture_output=False)
async def arun_researcher(state: PipelineState) -> dict:
    """Research every planned question and merge. Used by the CrewAI engine;
    the LangGraph engine runs `research_question_safely` as one node per question."""
    from app.config import get_llm, worker_uses_cli

    llm = get_llm(temperature=0.4)
    cli = worker_uses_cli()
    results = await asyncio.gather(*[
        research_question_safely(item, i, state.get("topic"), llm, cli=cli)
        for i, item in enumerate(plan_items(state))
    ])
    return merge_question_results(list(results))
