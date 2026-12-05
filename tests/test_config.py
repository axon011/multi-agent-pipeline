"""Config: the Claude CLI backend must not load the developer's own setup."""
import asyncio

import pytest

import app.config as config


def test_claude_backend_builds_isolated_sdk_options():
    llm = config.get_claude_llm("sonnet")
    options = llm._build_options(system_prompt="You are a planner.")
    assert options.setting_sources == []  # no user/project settings: no hooks, plugins, CLAUDE.md
    assert options.strict_mcp_config is True
    assert options.tools == []
    assert options.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert "no-session-persistence" in options.extra_args
    assert options.system_prompt == "You are a planner."
    assert ".claude" not in str(options.cwd)


def test_isolation_reaches_the_cli_command_line():
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

    options = config.get_claude_llm("sonnet")._build_options()
    options.cli_path = "claude"
    cmd = SubprocessCLITransport(prompt="hi", options=options)._build_command()
    # empty values: no settings source and no built-in tool is loaded
    assert "--setting-sources=" in cmd and "--tools=" in cmd
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd


def test_writer_and_repair_get_the_long_cap(monkeypatch):
    monkeypatch.setattr(config, "LLM_MAX_TOKENS", 1200)
    monkeypatch.setattr(config, "LLM_MAX_TOKENS_LONG", 2500)
    assert config.max_tokens_for("worker") == 1200
    assert config.max_tokens_for("long") == 2500
    monkeypatch.setattr(config, "LLM_MAX_TOKENS", 0)
    assert config.max_tokens_for("long") == 0  # no cap configured: provider default


def test_http_llm_has_a_timeout_and_one_retry(monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "test")
    llm = config._get_openai_llm()
    assert llm.request_timeout == 60 and llm.max_retries == 1


class _Recorder:
    def __init__(self):
        self.active = 0
        self.peak = 0
        self.modes = []

    def invoke(self, payload):
        import time

        self.modes.append("invoke")
        self.active += 1
        self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        self.active -= 1
        return payload

    async def ainvoke(self, payload):
        self.modes.append("ainvoke")
        return payload


@pytest.mark.asyncio
async def test_acall_serialises_cli_calls_and_uses_ainvoke_for_http():
    rec = _Recorder()
    await asyncio.gather(*[config.acall(rec, i, cli=True) for i in range(4)])
    assert rec.peak == 1 and rec.modes == ["invoke"] * 4
    assert await config.acall(rec, "x", cli=False) == "x"
    assert rec.modes[-1] == "ainvoke"
