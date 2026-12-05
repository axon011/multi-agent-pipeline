"""Planner: one LLM call turns a topic into research questions.

The reply is a JSON list. Each question carries what the router needs: an
intent, the key entities, and one search query per source in the form that
source handles best (a sentence for DuckDuckGo, keywords for the APIs).

Reading order: `plan_questions` is the whole flow. Structured output when
the backend offers it, else the exact-schema prompt. Small schema drift is
repaired (`normalise_item`), a broken reply is retried once, and if that
fails too the plan is read as numbered lines (`parse_numbered_lines`), which
the CrewAI engine shares.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from app.models.schemas import (
    MAX_QUESTION_CHARS,
    QUERY_KEYS,
    Intent,
    PipelineState,
    PlannedQuestion,
)
from app.observability import observe, trace_llm, update_current

logger = logging.getLogger(__name__)

QUESTION_CAP = {"brief": 3, "detailed": 5}

# The schema is written out key by key. In the benchmark a schema described
# in prose drifted on 3 of 9 replies; this form parsed first time on 8 of 8.
PLAN_SYSTEM = (
    "You are a research planner. Split the topic into exactly {n} research questions. Each question asks "
    "ONE thing, at most 180 characters, no markdown.\n"
    "Reply with a JSON array only, no prose, using exactly these keys:\n"
    '[{{"question": "...", "intent": "paper|code|docs|news|definition|how-to|comparison|regulation|cost", '
    '"entities": ["..."], "freshness": "any|recent", '
    '"queries": {{"web": "<the question as a natural search sentence>", '
    '"arxiv": "<3-7 keywords>", "wikipedia": "<1-4 words, the main concept>", '
    '"github": "<2-5 keywords>", "hackernews": "<2-5 keywords>"}}}}]\n'
    "Every value in queries is ONE string. Fill every query key."
)
PLAN_PROMPT = ChatPromptTemplate.from_messages([("system", PLAN_SYSTEM), ("user", "Topic: {topic}")])


def question_cap(depth: str) -> int:
    return QUESTION_CAP.get(depth, QUESTION_CAP["detailed"])


class _Queries(BaseModel):
    web: str = Field(description="the question as a natural search sentence")
    arxiv: str = Field(description="3-7 keywords")
    wikipedia: str = Field(description="1-4 words, the main concept")
    github: str = Field(description="2-5 keywords")
    hackernews: str = Field(description="2-5 keywords")


class _StructuredQuestion(BaseModel):
    question: str = Field(description="one thing, at most 180 characters, no markdown")
    intent: Intent
    entities: list[str]
    freshness: Literal["any", "recent"]
    queries: _Queries


class PlanSchema(BaseModel):
    """What a structured-output backend is asked to return."""

    questions: list[_StructuredQuestion]


@dataclass
class Plan:
    items: list[PlannedQuestion]
    mode: str  # structured | json | json_retry | numbered_fallback
    notes: list[str] = field(default_factory=list)  # why earlier attempts failed

    @property
    def questions(self) -> list[str]:
        return [item.question for item in self.items]


_NUMBERED_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?(\d{1,2})[.)](?:\*\*)?\s+(.+)$")
_INTENTS = set(Intent.__args__)
_QUERY_ALIASES = ("search_queries", "searches", "sources", "query")
_SOURCE_ALIASES = {"duckduckgo": "web", "ddg": "web", "hn": "hackernews", "hacker_news": "hackernews"}


def parse_numbered_lines(raw: str, cap: int) -> list[str]:
    """Fallback parser: keep only lines that start with a number.

    A preamble ("Here is a research plan:"), a sign-off or a markdown heading
    is not a question, and each one used to cost a search and an LLM call.
    """
    questions: list[str] = []
    for line in (raw or "").splitlines():
        match = _NUMBERED_RE.match(line)
        if not match:
            continue
        text = re.sub(r"[*_`#]+", "", match.group(2))
        text = " ".join(text.split())[:MAX_QUESTION_CHARS].strip()
        if len(text) >= 8:
            questions.append(text)
        if len(questions) >= cap:
            break
    return questions


def _first_wins(pairs: list[tuple[str, object]]) -> dict:
    """JSON object hook: on a duplicate key keep the first non-empty value."""
    out: dict = {}
    for key, value in pairs:
        if key not in out or out[key] in ("", None, [], {}):
            out[key] = value
    return out


def normalise_item(item: dict) -> dict:
    """Repair the schema drift seen in the benchmark instead of rejecting the plan.

    Handles: queries under another key ("searches"), a list where one string
    was asked for, a list of {source, query} objects, a source named
    "duckduckgo" instead of "web", too many entities, an unknown intent and
    an over-long question (cut at a word boundary).
    """
    item = dict(item)
    if "queries" not in item:
        for alias in _QUERY_ALIASES:
            if alias in item:
                item["queries"] = item.pop(alias)
                break
    raw_queries = item.get("queries") or {}
    if isinstance(raw_queries, list):
        raw_queries = {
            str(d.get("source", "")): d.get("query", "") for d in raw_queries if isinstance(d, dict)
        }
    queries: dict[str, str] = {}
    if isinstance(raw_queries, dict):
        for key, value in raw_queries.items():
            key = _SOURCE_ALIASES.get(str(key).lower().strip(), str(key).lower().strip())
            if isinstance(value, list):
                value = next((v for v in value if isinstance(v, str) and v.strip()), "")
            if key in QUERY_KEYS and isinstance(value, str) and value.strip() and key not in queries:
                queries[key] = " ".join(value.split())[:200]
    item["queries"] = queries

    question = " ".join(str(item.get("question", "")).split())
    if len(question) > MAX_QUESTION_CHARS:
        question = question[:MAX_QUESTION_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "?"
    item["question"] = question

    entities = item.get("entities") or []
    if isinstance(entities, str):
        entities = [entities]
    item["entities"] = [str(e).strip() for e in entities if str(e).strip()][:6]

    intent = str(item.get("intent", "")).lower().strip().replace("_", "-").replace("howto", "how-to")
    item["intent"] = intent if intent in _INTENTS else None
    item["freshness"] = "recent" if str(item.get("freshness", "")).lower() == "recent" else "any"
    return {k: item[k] for k in ("question", "intent", "entities", "freshness", "queries")}


def parse_plan_json(raw: str, cap: int) -> list[PlannedQuestion]:
    """Read the planner's JSON reply. Raises ValueError when it cannot be used."""
    match = re.search(r"\[.*\]", raw or "", re.S)  # tolerate code fences and stray prose
    if not match:
        raise ValueError("no JSON array in the planner reply")
    try:
        data = json.loads(match.group(0), object_pairs_hook=_first_wins)
    except json.JSONDecodeError as exc:
        raise ValueError(f"planner reply is not valid JSON: {exc.msg}") from exc
    items: list[PlannedQuestion] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        try:
            items.append(PlannedQuestion(**normalise_item(entry)))
        except ValidationError as exc:
            raise ValueError(f"planner question failed validation: {exc.errors()[0]['msg']}") from exc
    if not items:
        raise ValueError("planner reply held no questions")
    return items[:cap]


def plan_from_reply(raw: str, cap: int) -> Plan | None:
    """JSON first, numbered lines second. None when neither yields a question.

    Shared by both engines for replies that are already in hand.
    """
    try:
        return Plan(parse_plan_json(raw, cap), "json")
    except ValueError as exc:
        lines = parse_numbered_lines(raw, cap)
        if lines:
            return Plan([PlannedQuestion(question=q) for q in lines], "numbered_fallback", [str(exc)])
    return None


def _text(response) -> str:
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)


async def plan_questions(topic: str, depth: str, llm, *, cli: bool, structured: bool = False) -> Plan:
    """Ask the planner LLM for a plan and return at most `question_cap(depth)` questions.

    Order: structured output (if `structured`), the exact-schema prompt, the
    same prompt once more, then the numbered-line parser on the last reply.
    Raises RuntimeError when no attempt produced a question.
    """
    from app.config import acall

    cap = question_cap(depth)
    payload = {"topic": topic, "n": cap}
    notes: list[str] = []

    if structured:
        try:
            chain = PLAN_PROMPT | llm.with_structured_output(PlanSchema, method="json_schema")
            result = await acall(chain, payload, cli=cli)
            items = [PlannedQuestion(**normalise_item(q.model_dump())) for q in result.questions]
            if items:
                return Plan(items[:cap], "structured")
            notes.append("structured output returned no questions")
        except Exception as exc:  # noqa: BLE001 - any provider error falls back to the prompt path
            from app.usage import TokenBudgetExceeded

            if isinstance(exc, TokenBudgetExceeded):
                raise
            from app.config import structured_output_failed

            structured_output_failed()
            notes.append(f"structured output failed: {type(exc).__name__}")
            logger.warning("planner structured output failed, using the JSON prompt: %r", exc)

    chain = PLAN_PROMPT | llm
    raw = ""
    for attempt in (1, 2):
        raw = _text(await acall(chain, payload, cli=cli))
        update_current(output=raw[:2000])
        try:
            return Plan(parse_plan_json(raw, cap), "json" if attempt == 1 else "json_retry", notes)
        except ValueError as exc:
            notes.append(f"attempt {attempt}: {exc}")
            logger.warning("planner JSON attempt %d failed: %s", attempt, exc)

    lines = parse_numbered_lines(raw, cap)
    if not lines:
        raise RuntimeError("the planner produced no usable questions: " + "; ".join(notes))
    return Plan([PlannedQuestion(question=q) for q in lines], "numbered_fallback", notes)


def plan_to_state(plan: Plan) -> dict:
    """The state delta both engines write after planning."""
    delta: dict = {
        "plan": plan.questions,
        "plan_items": [item.model_dump() for item in plan.items],
        "plan_mode": plan.mode,
    }
    if plan.mode == "numbered_fallback":
        delta["flags"] = ["planner_fallback"]
    return delta


@observe(name="planner", as_type="agent", capture_input=False, capture_output=False)
async def run_planner(state: PipelineState) -> dict:
    from app.config import (
        get_planner_llm,
        planner_model_label,
        planner_uses_cli,
        use_structured_output,
    )

    use_opus = bool(state.get("use_opus_planner"))
    cli = planner_uses_cli()
    llm = get_planner_llm(use_opus=use_opus)
    with trace_llm(
        "planner.invoke",
        model=planner_model_label(use_opus),
        input={"topic": state["topic"], "depth": state["depth"]},
    ):
        plan = await plan_questions(
            state["topic"],
            state["depth"],
            llm,
            cli=cli,
            structured=use_structured_output(cli),
        )
        update_current(output={"mode": plan.mode, "questions": plan.questions})
    return plan_to_state(plan)
