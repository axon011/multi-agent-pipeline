import asyncio
import os
import shutil
import tempfile
from pathlib import Path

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
# Writer and repair return a whole report or several rewritten sentences, so
# they get a higher cap. Only applies when LLM_MAX_TOKENS is set at all.
LLM_MAX_TOKENS_LONG = int(os.getenv("LLM_MAX_TOKENS_LONG", "2500") or 2500)
# Per-call limits for HTTP backends. The OpenAI client defaults (600 s, 2
# retries) outlast Cloud Run's request limit while holding a demo slot.
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60") or 60)
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "1") or 1)
# "auto" asks OpenAI-compatible backends for a JSON-schema reply (planner,
# writer). "off" always uses the exact-schema prompt instead.
STRUCTURED_OUTPUT = os.getenv("STRUCTURED_OUTPUT", "auto").lower()


def _callbacks() -> list:
    from app.usage import UsageCallback

    return [UsageCallback()]


def worker_uses_cli() -> bool:
    return LLM_BACKEND == "claude"


def planner_uses_cli() -> bool:
    return LLM_BACKEND == "claude" or CLAUDE_CLI_AVAILABLE


def worker_model_label() -> str:
    """Model name for traces and logs (was hardcoded to a Claude label)."""
    return "claude-sonnet" if worker_uses_cli() else LLM_MODEL


def planner_model_label(use_opus: bool = False) -> str:
    if planner_uses_cli():
        return "claude-opus" if use_opus else "claude-sonnet"
    return LLM_MODEL


def max_tokens_for(role: str) -> int:
    """Output cap for a role. "long" is the writer and the repair call."""
    if LLM_MAX_TOKENS <= 0:
        return 0
    if role == "long":
        return max(LLM_MAX_TOKENS, LLM_MAX_TOKENS_LONG)
    return LLM_MAX_TOKENS


def get_llm(temperature: float = 0.3, role: str = "worker"):
    """Worker LLM (researcher, writer, critic). Backend is env-driven."""
    if worker_uses_cli():
        return get_claude_llm(model="sonnet")
    return _get_openai_llm(temperature, role=role)


def _get_openai_llm(temperature: float = 0.3, role: str = "worker") -> ChatOpenAI:
    """OpenAI-compatible client (Gemini, GLM, OpenRouter, or real OpenAI)."""
    cap = max_tokens_for(role)
    kwargs = {"max_tokens": cap} if cap > 0 else {}
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=temperature,
        callbacks=_callbacks(),
        timeout=LLM_TIMEOUT_S,
        max_retries=LLM_MAX_RETRIES,
        **kwargs,
    )


def claude_isolation_options() -> dict:
    """Claude Agent SDK options that keep the developer's own setup out of a call.

    By default the CLI loads the user's settings, hooks, plugins, MCP servers,
    CLAUDE.md and auto-memory into every call. A planner reply once began with
    text from a personal memory entry, and each call carried ~46k tokens of
    that context. With these options the same probe call carried 973 tokens,
    0 hook events, 0 tools and 0 MCP servers (measured 2026-12-05, CLI 2.1.337).

    Not `--bare`: that mode refuses the subscription's OAuth login.
    The CLI still adds its own environment block (account email, cwd, date).
    """
    workdir = Path(tempfile.gettempdir()) / "multi-agent-pipeline-llm"
    workdir.mkdir(exist_ok=True)
    return {
        "setting_sources": [],  # no user/project/local settings, so no hooks, plugins or CLAUDE.md
        "strict_mcp_config": True,  # only MCP servers passed here, and none are
        "tools": [],  # a plain completion: no built-in tools
        "cwd": str(workdir),  # not the repo, so no project memory or CLAUDE.md applies
        "env": {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
        "extra_args": {"no-session-persistence": None},  # leave no transcript behind
    }


def _isolated_claude_class():
    from langchain_claude_code import ChatClaudeCode

    class IsolatedClaudeCode(ChatClaudeCode):
        """ChatClaudeCode that always applies `claude_isolation_options()`."""

        def _build_options(self, **overrides):
            options = super()._build_options(**overrides)
            isolation = claude_isolation_options()
            isolation["env"] = {**(options.env or {}), **isolation["env"]}
            for key, value in isolation.items():
                setattr(options, key, value)
            return options

    return IsolatedClaudeCode


def get_claude_llm(model: str = "sonnet"):
    """Claude via CLI/subscription. `model` accepts 'sonnet', 'opus', 'haiku'.

    Only works when a logged-in Claude CLI is on PATH — i.e. local dev.
    Cloud deployments should use the OpenAI-compatible backend instead.
    Runs isolated from the developer's `~/.claude` setup, see
    `claude_isolation_options`.
    """
    return _isolated_claude_class()(
        model=model, permission_mode="default", callbacks=_callbacks()
    )


def get_planner_llm(use_opus: bool = False):
    """Planner LLM. Falls back to the worker backend when Claude CLI isn't
    available (e.g. on a remote host with no logged-in subscription).

    Local dev with Claude CLI → Claude Sonnet/Opus via subscription.
    Cloud (LLM_BACKEND != 'claude' AND no Claude CLI) → same model as workers.
    """
    if planner_uses_cli():
        return get_claude_llm(model="opus" if use_opus else "sonnet")
    return _get_openai_llm(temperature=0.3)


# The Claude CLI cannot be spawned concurrently: parallel subprocesses race on
# auth/setup and fail with "Failed to start Claude Code". One call at a time.
_cli_locks: dict[int, asyncio.Lock] = {}


def _cli_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    return _cli_locks.setdefault(id(loop), asyncio.Lock())


async def acall(runnable, payload, *, cli: bool):
    """Invoke an LLM runnable from async code.

    HTTP backends use `ainvoke`, so cancelling the request cancels the call.
    The Claude CLI spawns a subprocess that fails inside uvicorn's running
    loop on Windows, so it runs in a worker thread, one call at a time.
    """
    if not cli:
        return await runnable.ainvoke(payload)
    async with _cli_lock():
        return await asyncio.to_thread(runnable.invoke, payload)


# Set to False after a backend rejects a JSON-schema request, so the pipeline
# does not pay for a failing structured call on every run.
_structured_ok = True


def use_structured_output(cli: bool) -> bool:
    return not cli and STRUCTURED_OUTPUT != "off" and _structured_ok


def structured_output_failed() -> None:
    global _structured_ok
    _structured_ok = False
