import os
import shutil

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

CLAUDE_CLI_AVAILABLE = bool(shutil.which("claude"))

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.z.ai/api/coding/paas/v4")
LLM_MODEL = os.getenv("LLM_MODEL", "glm-5-turbo")
# "glm" (default) uses Z.ai's GLM-5-turbo for researcher+writer.
# "claude" routes researcher+writer through the Claude CLI subscription
# (free for the user but slower because each call shells out).
LLM_BACKEND = os.getenv("LLM_BACKEND", "glm").lower()
# Hard cap on output tokens per LLM call (demo cost guard). 0 = provider default.
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "0") or 0)


def _callbacks() -> list:
    from app.usage import UsageCallback

    return [UsageCallback()]


def worker_model_label() -> str:
    """Model name for traces and logs (was hardcoded to a Claude label)."""
    return "claude-sonnet" if LLM_BACKEND == "claude" else LLM_MODEL


def planner_model_label(use_opus: bool = False) -> str:
    if LLM_BACKEND == "claude" or CLAUDE_CLI_AVAILABLE:
        return "claude-opus" if use_opus else "claude-sonnet"
    return LLM_MODEL


def get_llm(temperature: float = 0.3):
    """Worker LLM (researcher + writer). Backend is env-driven."""
    if LLM_BACKEND == "claude":
        return get_claude_llm(model="sonnet")
    return _get_openai_llm(temperature)


def _get_openai_llm(temperature: float = 0.3) -> ChatOpenAI:
    """OpenAI-compatible client (GLM, OpenRouter, or real OpenAI)."""
    kwargs = {"max_tokens": LLM_MAX_TOKENS} if LLM_MAX_TOKENS > 0 else {}
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=temperature,
        callbacks=_callbacks(),
        **kwargs,
    )


def get_claude_llm(model: str = "sonnet"):
    """Claude via CLI/subscription. `model` accepts 'sonnet', 'opus', 'haiku'.

    Only works when a logged-in Claude CLI is on PATH — i.e. local dev.
    Cloud deployments should use the OpenAI-compatible backend instead.
    """
    from langchain_claude_code import ChatClaudeCode
    return ChatClaudeCode(model=model, permission_mode="default", callbacks=_callbacks())


def get_planner_llm(use_opus: bool = False):
    """Planner LLM. Falls back to the worker backend when Claude CLI isn't
    available (e.g. on a remote host with no logged-in subscription).

    Local dev with Claude CLI → Claude Sonnet/Opus via subscription.
    Cloud (LLM_BACKEND != 'claude' AND no Claude CLI) → same model as workers.
    """
    if LLM_BACKEND == "claude" or CLAUDE_CLI_AVAILABLE:
        return get_claude_llm(model="opus" if use_opus else "sonnet")
    return _get_openai_llm(temperature=0.3)
