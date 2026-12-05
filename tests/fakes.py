"""Fake LLMs for offline tests."""
from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


def scripted_llm(*replies, finish_reason: str | None = None):
    """A chat model that returns `replies` in order and records its prompts.

    A reply may be a string or a callable taking the prompt text.
    """
    calls: list[str] = []
    queue = list(replies)

    def _respond(prompt_value):
        text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        calls.append(text)
        if not queue:
            raise AssertionError(f"unexpected LLM call #{len(calls)}: {text[:200]}")
        reply = queue.pop(0)
        if callable(reply):
            reply = reply(text)
        if isinstance(reply, AIMessage):
            return reply
        meta = {"finish_reason": finish_reason} if finish_reason else {}
        return AIMessage(content=reply, response_metadata=meta)

    llm = RunnableLambda(_respond)
    llm.calls = calls  # type: ignore[attr-defined]
    llm.remaining = queue  # type: ignore[attr-defined]
    return llm


def routed_llm(handler):
    """A chat model whose reply is `handler(prompt_text)`; records prompts."""
    calls: list[str] = []

    def _respond(prompt_value):
        text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        calls.append(text)
        reply = handler(text)
        return reply if isinstance(reply, AIMessage) else AIMessage(content=reply)

    llm = RunnableLambda(_respond)
    llm.calls = calls  # type: ignore[attr-defined]
    return llm


__all__ = ["GenericFakeChatModel", "routed_llm", "scripted_llm"]
