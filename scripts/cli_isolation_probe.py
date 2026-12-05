"""Count what the Claude CLI loads into one call, with and without the app's isolation options.

    python scripts/cli_isolation_probe.py            # both runs
    python scripts/cli_isolation_probe.py isolated   # one run

Prints counts only (tools, MCP servers, hook events, context tokens), never
the content, so the output is safe to commit. Needs a logged-in `claude` CLI.
The isolated run uses `app.config.claude_isolation_options()`, the same
options every pipeline call gets.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROMPT = "Reply with the single word: ok"


async def probe(label: str, extra: dict) -> dict:
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, SystemMessage, query

    options = ClaudeAgentOptions(model="sonnet", permission_mode="default", include_hook_events=True, **extra)
    init: dict = {}
    usage: dict = {}
    hook_events = 0
    async for message in query(prompt=PROMPT, options=options):
        if isinstance(message, SystemMessage):
            if message.subtype == "init":
                init = message.data
            elif "hook" in (message.subtype or ""):
                hook_events += 1
        elif isinstance(message, ResultMessage):
            usage = message.usage or {}

    def count(key: str) -> int:
        value = init.get(key)
        return len(value) if isinstance(value, (list, dict)) else 0

    return {
        "run": label,
        "tools": count("tools"),
        "mcp_servers": count("mcp_servers"),
        "plugins": count("plugins"),
        "hook_events": hook_events,
        "context_tokens": sum(
            int(usage.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        ),
    }


async def main(which: str) -> None:
    from app.config import claude_isolation_options

    if which in ("default", "both"):
        print(json.dumps(await probe("default", {})))
    if which in ("isolated", "both"):
        print(json.dumps(await probe("isolated", claude_isolation_options())))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "both"))
