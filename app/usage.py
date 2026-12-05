"""Per-request token and cost accounting.

Every LLM client built in `app.config` gets a `UsageCallback`. The callback
adds each call's token counts to the `RunUsage` bound to the current request
(a ContextVar, so parallel researcher calls in `asyncio.gather` and worker
threads from `asyncio.to_thread` all land on the same object).

It also enforces the per-request token budget: once a run has used
`token_budget` tokens, the next LLM call raises `TokenBudgetExceeded` before
it is sent, so one request can never run away with the bill.
"""
from __future__ import annotations

import logging
import os
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


# USD per 1M tokens for the OpenAI-compatible worker model. When unset we
# assume a deliberately high price so the daily spend cap errs on the side
# of stopping early rather than overspending.
PRICE_INPUT_PER_MTOK = _env_float("PRICE_INPUT_PER_MTOK", 1.0)
PRICE_OUTPUT_PER_MTOK = _env_float("PRICE_OUTPUT_PER_MTOK", 5.0)


class TokenBudgetExceeded(RuntimeError):
    """Raised when a request has used up its token budget."""


@dataclass
class RunUsage:
    token_budget: int = 0  # 0 = unlimited
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    # Cost reported by the provider itself (Claude CLI reports total_cost_usd).
    # When present it wins over the token x price estimate.
    reported_cost_usd: float = 0.0
    # Calls whose token counts were estimated because the provider sent none.
    estimated_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        if self.reported_cost_usd > 0:
            return self.reported_cost_usd
        return (
            self.input_tokens * PRICE_INPUT_PER_MTOK
            + self.output_tokens * PRICE_OUTPUT_PER_MTOK
        ) / 1_000_000

    def add(self, input_tokens: int, output_tokens: int, reported_cost: float = 0.0) -> None:
        with self._lock:
            self.input_tokens += max(0, int(input_tokens))
            self.output_tokens += max(0, int(output_tokens))
            self.reported_cost_usd += max(0.0, float(reported_cost))
            self.llm_calls += 1

    def check_budget(self) -> None:
        if self.token_budget and self.total_tokens >= self.token_budget:
            raise TokenBudgetExceeded(
                f"request token budget of {self.token_budget} exhausted "
                f"({self.total_tokens} used)"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "estimated_calls": self.estimated_calls,
            "cost_usd": round(self.cost_usd, 6),
        }


_current: ContextVar[RunUsage | None] = ContextVar("run_usage", default=None)


def start_run(token_budget: int = 0) -> RunUsage:
    """Bind a fresh RunUsage to the current context and return it."""
    usage = RunUsage(token_budget=token_budget)
    _current.set(usage)
    return usage


def current() -> RunUsage | None:
    return _current.get()


def extract_usage(response: Any) -> tuple[int, int, float]:
    """Pull (input_tokens, output_tokens, reported_cost) out of an LLMResult.

    Handles the two shapes this project sees:
    - langchain-openai: `message.usage_metadata` (and `llm_output.token_usage`)
    - langchain-claude-code: `generation_info.usage` + `total_cost_usd`
    """
    in_tok = out_tok = 0
    cost = 0.0
    for gen_list in getattr(response, "generations", None) or []:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            meta = getattr(msg, "usage_metadata", None) if msg is not None else None
            info = getattr(gen, "generation_info", None) or {}
            if meta:
                in_tok += int(meta.get("input_tokens", 0) or 0)
                out_tok += int(meta.get("output_tokens", 0) or 0)
            elif isinstance(info.get("usage"), dict):
                u = info["usage"]
                in_tok += int(u.get("input_tokens", 0) or 0)
                in_tok += int(u.get("cache_read_input_tokens", 0) or 0)
                in_tok += int(u.get("cache_creation_input_tokens", 0) or 0)
                out_tok += int(u.get("output_tokens", 0) or 0)
            cost += float(info.get("total_cost_usd", 0.0) or 0.0)

    if in_tok == 0 and out_tok == 0:
        token_usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
        in_tok = int(token_usage.get("prompt_tokens", 0) or 0)
        out_tok = int(token_usage.get("completion_tokens", 0) or 0)
    return in_tok, out_tok, cost


def estimate_tokens(text: str) -> int:
    # shortcut: 4 characters per token is a rough average for English text and undercounts code and
    # non-Latin scripts. upgrade: if a provider that reports no usage becomes the deployed backend,
    # count with that provider's tokenizer instead.
    return (len(text) + 3) // 4


def _output_text(response: Any) -> str:
    parts: list[str] = []
    for gen_list in getattr(response, "generations", None) or []:
        for gen in gen_list:
            parts.append(str(getattr(gen, "text", "") or ""))
    return "".join(parts)


class UsageCallback(BaseCallbackHandler):
    """LangChain callback: budget check before a call, accounting after it.

    A provider that reports no token usage would make every call look free,
    and the token budget and the daily spend cap would never trip. For such a
    reply the tokens are estimated from the prompt and reply length instead.
    """

    # Without this LangChain logs and swallows exceptions from handlers,
    # which would make the budget check a no-op.
    raise_error = True

    def __init__(self) -> None:
        self._prompt_chars: dict[Any, int] = {}

    def _start(self, run_id: Any, chars: int) -> None:
        usage = current()
        if usage is not None:
            usage.check_budget()
            self._prompt_chars[run_id] = chars

    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        self._start(run_id, sum(len(str(p)) for p in prompts or []))

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        chars = sum(len(str(getattr(m, "content", m))) for batch in messages or [] for m in batch)
        self._start(run_id, chars)

    def on_llm_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._prompt_chars.pop(run_id, None)

    def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        prompt_chars = self._prompt_chars.pop(run_id, 0)
        usage = current()
        if usage is None:
            return
        in_tok, out_tok, cost = extract_usage(response)
        if in_tok == 0 and out_tok == 0:
            in_tok = (prompt_chars + 3) // 4
            out_tok = estimate_tokens(_output_text(response))
            if in_tok or out_tok:
                usage.estimated_calls += 1
                logger.warning(
                    "provider reported no token usage; estimated %d in / %d out from text length",
                    in_tok,
                    out_tok,
                )
        usage.add(in_tok, out_tok, cost)
