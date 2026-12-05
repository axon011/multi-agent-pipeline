"""CrewAI LLM that delegates to whatever LangChain chat model the app is configured with.

CrewAI's `Agent.llm` takes a string (routed through LiteLLM, which needs its
own provider key) or a `BaseLLM`. This bridge wraps the model `app.config`
returns, so the CrewAI engine runs on the same backend as the LangGraph
engine: the Claude CLI locally, the OpenAI-compatible endpoint in the cloud.
Token accounting and the request budget come along, because they are
callbacks on the wrapped model.
"""
from __future__ import annotations

from typing import Any

from crewai.llms.base_llm import BaseLLM
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


def to_langchain_messages(messages: str | list[dict[str, Any]]) -> list:
    if isinstance(messages, str):
        return [HumanMessage(content=messages)]
    out: list = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            out.append(SystemMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
        else:
            out.append(HumanMessage(content=content))
    return out


class LangChainCrewLLM(BaseLLM):
    """Bridges CrewAI's BaseLLM contract to a LangChain chat model."""

    llm_type: str = "langchain_bridge"
    model: str = "worker"
    _inner: Any = None
    _truncated: bool = False

    def __init__(self, inner: Any, model: str = "worker", **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self._inner = inner
        self._truncated = False

    @property
    def truncated(self) -> bool:
        """True when the last reply stopped at the output-token cap."""
        return self._truncated

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        from app.agents.writer import hit_length_cap

        response = self._inner.invoke(to_langchain_messages(messages))
        self._truncated = hit_length_cap(response)
        content = response.content if hasattr(response, "content") else response
        return content if isinstance(content, str) else str(content)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 200_000
