"""Token/cost accounting and the per-request token budget."""
import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app import usage
from app.usage import RunUsage, TokenBudgetExceeded, UsageCallback, extract_usage


def _result(**gen_kwargs) -> LLMResult:
    return LLMResult(generations=[[ChatGeneration(**gen_kwargs)]])


def test_extract_usage_openai_shape():
    msg = AIMessage(
        content="x",
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    )
    assert extract_usage(_result(message=msg)) == (120, 30, 0.0)


def test_extract_usage_claude_cli_shape_counts_cache_tokens_and_cost():
    info = {
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 50,
            "output_tokens": 40,
        },
        "total_cost_usd": 0.0123,
    }
    assert extract_usage(_result(message=AIMessage(content="x"), generation_info=info)) == (
        1060,
        40,
        0.0123,
    )


def test_extract_usage_falls_back_to_llm_output():
    res = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="x"))]],
        llm_output={"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    )
    assert extract_usage(res) == (7, 3, 0.0)


def test_cost_uses_price_table_unless_provider_reports_cost(monkeypatch):
    monkeypatch.setattr(usage, "PRICE_INPUT_PER_MTOK", 0.10)
    monkeypatch.setattr(usage, "PRICE_OUTPUT_PER_MTOK", 0.40)
    u = RunUsage()
    u.add(1_000_000, 500_000)
    assert u.cost_usd == pytest.approx(0.10 + 0.20)
    u.add(0, 0, reported_cost=0.05)
    assert u.cost_usd == pytest.approx(0.05)  # reported cost wins


def test_budget_check_blocks_the_next_llm_call():
    """The callback must raise, not be swallowed by LangChain's handler manager."""
    llm = FakeListChatModel(responses=["a", "b"], callbacks=[UsageCallback()])
    run = usage.start_run(token_budget=100)
    llm.invoke("hi")  # first call allowed (FakeListChatModel reports no usage)
    run.add(90, 20)  # now 110 >= 100
    with pytest.raises(TokenBudgetExceeded):
        llm.invoke("hi again")


def test_usage_reaches_gathered_tasks_and_worker_threads():
    """Researcher fans out with asyncio.gather + asyncio.to_thread; all calls count."""

    async def main():
        run = usage.start_run()

        def call():
            usage.current().add(10, 5)

        await asyncio.gather(*(asyncio.to_thread(call) for _ in range(4)))
        return run

    run = asyncio.run(main())
    assert (run.llm_calls, run.input_tokens, run.output_tokens) == (4, 40, 20)


def test_a_reply_without_usage_is_estimated_so_the_budget_still_trips():
    # FakeListChatModel reports no token usage, like a provider that omits it.
    run = usage.start_run(token_budget=20)
    llm = FakeListChatModel(responses=["x" * 80, "never sent"], callbacks=[UsageCallback()])
    llm.invoke("p" * 40)
    assert run.output_tokens == 20 and run.input_tokens >= 10  # 80 and 40+ characters at 4 per token
    assert run.estimated_calls == 1 and run.cost_usd > 0
    with pytest.raises(TokenBudgetExceeded):
        llm.invoke("again")


def test_reported_usage_is_never_replaced_by_an_estimate():
    run = usage.start_run()
    gen = SimpleNamespace(message=SimpleNamespace(usage_metadata={"input_tokens": 7, "output_tokens": 3}),
                          generation_info={}, text="x" * 400)
    UsageCallback().on_llm_end(SimpleNamespace(generations=[[gen]], llm_output={}), run_id="r")
    assert (run.input_tokens, run.output_tokens, run.estimated_calls) == (7, 3, 0)
