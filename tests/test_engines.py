"""Both engines, end to end with fakes: fan-out, the critic loop, and one event contract."""
import asyncio
import json
import re

import pytest

import app.config as config
import app.routes.research as routes
from app.agents import researcher
from app.crew.llm import LangChainCrewLLM
from app.crew.pipeline import crew_plan, crew_updates, crew_write
from app.events import events_for_update, initial_state, start_event
from app.graph.pipeline import fan_out, langgraph_updates
from app.models.schemas import ResearchRequest
from app.tools.search import SearchResult
from app.tools.sources import SearchOutcome
from tests.fakes import routed_llm, scripted_llm

EVIDENCE = (
    "Low-Rank Adaptation (LoRA) freezes the pretrained model weights and injects trainable rank "
    "decomposition matrices into each layer of the Transformer architecture. LoRA can reduce the "
    "number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times."
)
QUESTIONS = ["What does LoRA freeze?", "How much memory does LoRA save?", "Who maintains zzzunknown?"]
PLAN_JSON = json.dumps([
    {"question": q, "intent": "paper", "entities": ["LoRA"], "freshness": "any",
     "queries": {"web": q, "arxiv": "LoRA", "wikipedia": "LoRA", "github": "lora", "hackernews": "lora"}}
    for q in QUESTIONS
])
WRITER_JSON = json.dumps({
    "summary": "LoRA trains small matrices instead of the full model [1].",
    "key_findings": [
        "LoRA freezes the pretrained model weights [1].",
        "LoRA was invented in 1987 by a bakery in Vienna [1].",
    ],
    "analysis": "LoRA can reduce the number of trainable parameters by 10,000 times [1].",
    "conclusion": "LoRA is cheap to train.",
})


def _worker(prompt: str) -> str:
    if "Flagged sentences" in prompt:
        return json.dumps([{"id": int(n), "action": "delete"} for n in re.findall(r"\[Sentence (\d+)\]", prompt)])
    if "Claims to audit" in prompt:
        return json.dumps([
            {"index": int(n), "verdict": "unsupported", "quote": "", "reason": "not in the source"}
            for n in re.findall(r"\[Claim (\d+)\]", prompt)
        ])
    if "Return the JSON object now" in prompt:
        return WRITER_JSON
    return "LoRA freezes the pretrained model weights [1]."


@pytest.fixture
def offline(monkeypatch):
    """Fake planner, worker, search and page reading. Returns the fake LLMs."""
    worker = routed_llm(_worker)
    planner = routed_llm(lambda prompt: PLAN_JSON)
    monkeypatch.setattr(config, "get_llm", lambda temperature=0.3, role="worker": worker)
    monkeypatch.setattr(config, "get_planner_llm", lambda use_opus=False: planner)
    monkeypatch.setattr(config, "LLM_BACKEND", "glm")
    monkeypatch.setattr(config, "LLM_MODEL", "fake-model")
    monkeypatch.setattr(config, "CLAUDE_CLI_AVAILABLE", False)
    monkeypatch.setattr(config, "STRUCTURED_OUTPUT", "off")

    def results_for(query: str) -> list[SearchResult]:
        if "zzzunknown" in query:
            return []
        slug = "freeze" if "freeze" in query else "memory"
        return [SearchResult(title=f"LoRA {slug}", url=f"https://arxiv.org/abs/{slug}", snippet="LoRA",
                             source="duckduckgo", text=EVIDENCE)]

    async def fake_queries(queries, max_per_source=3):
        return {s: SearchOutcome(s, q, results_for(q) if s == "duckduckgo" else []) for s, q in queries.items()}

    async def fake_retry(source, query, max_results=3):
        return SearchOutcome(source, query, [])

    async def no_pages(question, results):
        return None

    monkeypatch.setattr(researcher, "search_queries", fake_queries)
    monkeypatch.setattr(researcher, "search_with_retry", fake_retry)
    monkeypatch.setattr(researcher, "_read_pages", no_pages)
    return {"worker": worker, "planner": planner}


async def _run(engine: str, enable_critic: bool = True) -> list[tuple[str, dict]]:
    request = ResearchRequest(topic="LoRA fine-tuning", depth="brief", engine=engine, enable_critic=enable_critic)
    return [(event, data) async for event, data in routes.run_events(request, {})]


def _shape(events: list[tuple[str, dict]]) -> list:
    """Event names with their data keys, the part of the contract the UI depends on.

    Questions are researched in parallel and may finish in any order, so the
    per-question events are grouped by question index before comparing.
    """
    shape: list = []
    per_question: dict[int, list] = {}
    index = None
    for event, data in events:
        entry = (event, tuple(sorted(data)))
        if event == "stage" and data["node"] == "research_question":
            index = len(per_question)
            per_question[index] = [entry]
        elif index is not None and event in ("question", "research_failed"):
            per_question[index].append(entry)
        else:
            index = None
            shape.append(entry)
    return [shape, sorted(per_question.values())]


# ── LangGraph ────────────────────────────────────────────────────────────────


def test_fan_out_sends_one_payload_per_question_and_skips_research_without_a_plan():
    sends = fan_out({"topic": "T", "plan_items": [{"question": "A?"}, {"question": "B?"}]})
    assert [s.node for s in sends] == ["research_question", "research_question"]
    assert [s.arg["index"] for s in sends] == [0, 1] and sends[1].arg["item"] == {"question": "B?"}
    assert fan_out({"topic": "T", "plan_items": []}) == "researcher"


@pytest.mark.asyncio
async def test_langgraph_runs_one_node_per_question_then_merges_and_loops_through_the_critic(offline):
    state = initial_state("LoRA fine-tuning", "brief")
    updates = [(node, delta) async for node, delta in langgraph_updates(state)]
    nodes = [node for node, _ in updates]
    assert nodes[0] == "planner" and nodes.count("research_question") == 3
    assert nodes[4:] == ["researcher", "writer", "critic", "writer_repair", "critic"]

    merged = dict(updates[4][1])
    assert len(merged["research_notes"]) == 2 and len(merged["sources"]) == 2
    assert [r["question"] for r in merged["routing"]] == QUESTIONS  # plan order, whatever finished first
    assert merged["research_failed"][0]["question"] == QUESTIONS[2]
    # each note cites its own source after renumbering
    assert "[1]" in merged["research_notes"][0] and "[2]" in merged["research_notes"][1]

    repaired = updates[-2][1]["report"]
    assert "bakery" not in repaired and "freezes the pretrained model weights" in repaired
    assert updates[-1][1]["repair_decision"] == "end"


# ── one contract for both engines ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_both_engines_emit_the_same_event_sequence_and_report(offline):
    graph, crew = await _run("langgraph"), await _run("crew")
    assert _shape(graph) == _shape(crew)

    names = [event for event, _ in graph]
    assert names[0] == "start" and names[-1] == "complete"
    assert names.count("question") == 3 and names.count("research_failed") == 1
    assert names.count("critique") == 2
    assert [d["node"] for e, d in graph if e == "stage"] == [d["node"] for e, d in crew if e == "stage"]

    g, c = graph[-1][1], crew[-1][1]
    assert g["full_report"] == c["full_report"] and "bakery" not in g["full_report"]
    assert g["key_findings"] == c["key_findings"] == ["LoRA freezes the pretrained model weights [1]."]
    assert g["critique"]["score"] == c["critique"]["score"] == 1.0
    assert g["failed_questions"] == c["failed_questions"]
    assert [s["url"] for s in g["sources"]] == [s["url"] for s in c["sources"]]


@pytest.mark.asyncio
async def test_both_engines_skip_the_critic_the_same_way_when_it_is_off(offline):
    graph, crew = await _run("langgraph", enable_critic=False), await _run("crew", enable_critic=False)
    assert _shape(graph) == _shape(crew)
    assert "critique" not in [event for event, _ in graph] and graph[-1][1]["critique"] is None


def test_start_event_names_the_configured_models_not_a_fixed_label(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "glm")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-test")
    monkeypatch.setattr(config, "CLAUDE_CLI_AVAILABLE", False)
    _, data = start_event("T", "brief", "crew", True, False)
    assert data["worker_model"] == data["planner_model"] == "gemini-test"
    monkeypatch.setattr(config, "CLAUDE_CLI_AVAILABLE", True)
    assert start_event("T", "brief", "crew", True, True)[1]["planner_model"] == "claude-opus"


def test_question_events_carry_routing_and_failures():
    result = {"index": 1, "question": "Q?", "failed": "no search results from duckduckgo",
              "routing": {"question": "Q?", "sources": ["duckduckgo"], "reasons": {"duckduckgo": "always"}}}
    events = events_for_update("research_question", {"question_results": [result]}, {})
    assert events[0] == ("stage", {"node": "research_question",
                                   "label": "Searched and read sources for one question", "question": "Q?"})
    assert events[1][0] == "question" and events[1][1]["index"] == 1
    assert events[1][1]["reasons"] == {"duckduckgo": "always"}
    assert events[2] == ("research_failed", {"question": "Q?", "reason": "no search results from duckduckgo"})


# ── run deadline ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_run_past_the_deadline_ends_with_an_error_event(monkeypatch):
    async def stuck(state):
        yield "planner", {"plan": ["Q?"], "plan_items": [{"question": "Q?"}]}
        await asyncio.sleep(30)

    monkeypatch.setattr(routes, "engine_updates", lambda engine, state: stuck(state))
    monkeypatch.setattr(routes, "RUN_DEADLINE_S", 0.05)
    outcome: dict = {}
    request = ResearchRequest(topic="LoRA", depth="brief")
    events = [(e, d) async for e, d in routes.run_events(request, outcome)]
    assert [e for e, _ in events] == ["start", "stage", "plan", "error"]
    assert "took longer than" in events[-1][1]["message"] and "RunDeadlineExceeded" in outcome["error"]


# ── CrewAI specifics ─────────────────────────────────────────────────────────


def test_bridge_passes_messages_through_and_records_a_reply_cut_at_the_cap():
    inner = scripted_llm("full reply", "cut rep", finish_reason=None)
    llm = LangChainCrewLLM(inner, model="fake-model")
    assert llm.call([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}]) == "full reply"
    assert "be brief" in inner.calls[0] and "hello" in inner.calls[0]
    assert llm.truncated is False and llm.model == "fake-model"

    cut = LangChainCrewLLM(scripted_llm("cut rep", finish_reason="length"), model="fake-model")
    assert cut.call("hello") == "cut rep" and cut.truncated is True


@pytest.mark.asyncio
async def test_crew_planner_asks_again_after_an_unusable_reply(monkeypatch):
    planner = scripted_llm("I cannot help with that.", PLAN_JSON)
    monkeypatch.setattr(config, "get_planner_llm", lambda use_opus=False: planner)
    monkeypatch.setattr(config, "CLAUDE_CLI_AVAILABLE", False)
    plan = await crew_plan("LoRA fine-tuning", "brief", False)
    assert plan.mode == "json_retry" and plan.questions == QUESTIONS
    assert plan.items[0].queries["arxiv"] == "LoRA"
    assert "exactly 3 research questions" in planner.calls[0]  # the shared schema prompt, capped by depth

    monkeypatch.setattr(config, "get_planner_llm", lambda use_opus=False: scripted_llm("no", "still no"))
    with pytest.raises(RuntimeError, match="no usable questions"):
        await crew_plan("LoRA fine-tuning", "brief", False)


@pytest.mark.asyncio
async def test_crew_writer_flags_a_truncated_reply_and_skips_the_call_without_notes(monkeypatch):
    cut = scripted_llm(WRITER_JSON[:150], finish_reason="length")
    monkeypatch.setattr(config, "get_llm", lambda temperature=0.3, role="worker": cut)
    monkeypatch.setattr(config, "LLM_BACKEND", "glm")
    result = await crew_write("LoRA", "brief", ["**Q**\nLoRA freezes the weights [1]."])
    assert "writer_truncated" in result.flags and "LoRA trains small matrices" in result.report

    unused = scripted_llm()
    monkeypatch.setattr(config, "get_llm", lambda temperature=0.3, role="worker": unused)
    assert (await crew_write("LoRA", "brief", [])).flags == ["no_research_notes"]
    assert unused.calls == []


@pytest.mark.asyncio
async def test_crew_engine_uses_the_configured_backend_for_every_step(offline):
    nodes = [node async for node, _ in crew_updates(initial_state("LoRA fine-tuning", "brief"))]
    assert nodes == ["planner", "research_question", "research_question", "research_question",
                     "researcher", "writer", "critic", "writer_repair", "critic"]
    assert len(offline["planner"].calls) == 1
    assert any("Return the JSON object now" in call for call in offline["worker"].calls)
