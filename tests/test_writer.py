"""Writer: structured fields, the length-cap flag, depth targets and the fallbacks."""
import json

import pytest
from langchain_core.messages import AIMessage

from app.agents.writer import (
    NO_NOTES_REPORT,
    hit_length_cap,
    result_from_reply,
    salvage_fields,
    scrape_key_findings,
    write_report,
    writer_instructions,
)
from tests.fakes import scripted_llm

REPLY = {
    "summary": "LoRA adapts large models cheaply [1]. It trains small matrices instead of all weights [2].",
    "key_findings": ["- LoRA cuts trainable parameters by 10,000 times [1].", "2. It adds no inference latency [2]."],
    "analysis": "LoRA freezes the base weights [1].\n\nAdapters are a few megabytes [2].",
    "conclusion": "LoRA is the default fine-tuning method [1].",
}


def test_structured_reply_becomes_fields_and_a_fixed_layout_report():
    result = result_from_reply("```json\n" + json.dumps(REPLY) + "\n```")
    assert result.flags == []
    assert result.summary.startswith("LoRA adapts large models")
    assert result.key_findings == [
        "LoRA cuts trainable parameters by 10,000 times [1].",
        "It adds no inference latency [2].",
    ]
    headings = [line for line in result.report.splitlines() if line.startswith("## ")]
    assert headings == ["## Executive Summary", "## Key Findings", "## Detailed Analysis", "## Conclusion"]
    assert "- LoRA cuts trainable parameters by 10,000 times [1]." in result.report


def test_finish_reason_length_is_detected_for_openai_and_anthropic_shapes():
    assert hit_length_cap(AIMessage(content="x", response_metadata={"finish_reason": "length"}))
    assert hit_length_cap(AIMessage(content="x", response_metadata={"stop_reason": "max_tokens"}))
    assert not hit_length_cap(AIMessage(content="x", response_metadata={"finish_reason": "stop"}))
    assert not hit_length_cap(AIMessage(content="x"))


def test_truncated_reply_is_flagged_and_complete_fields_are_kept():
    full = json.dumps(REPLY)
    cut = full[: full.index("Adapters are a few") + 12]  # the cap hit inside "analysis"
    result = result_from_reply(cut, truncated=True)
    assert result.flags == ["writer_truncated"]
    assert result.summary == REPLY["summary"] and len(result.key_findings) == 2
    assert "LoRA freezes the base weights [1]." in result.report
    assert "Adapters are a" not in result.report  # the half sentence is dropped
    assert result.report.rstrip().endswith("## Conclusion")
    assert salvage_fields("no json here") is None


def test_non_json_reply_falls_back_to_markdown_scraping_and_is_flagged():
    markdown = (
        "## Executive Summary\nLoRA adapts large language models cheaply by training small matrices [1].\n\n"
        "## Key Findings\n- LoRA cuts trainable parameters by 10,000 times [1].\n- It adds no latency at inference [2].\n\n"
        "## Detailed Analysis\n- A bullet in the analysis that is not a key finding [1].\n"
    )
    result = result_from_reply(markdown)
    assert result.flags == ["writer_unstructured"] and result.report == markdown.strip()
    assert result.summary.startswith("LoRA adapts large language models")
    assert result.key_findings == [
        "LoRA cuts trainable parameters by 10,000 times [1].",
        "It adds no latency at inference [2].",
    ]
    assert scrape_key_findings("no bullets at all") == []


def test_depth_reaches_the_prompt_as_a_word_target():
    brief, detailed = writer_instructions("brief"), writer_instructions("detailed")
    assert "about 450 words" in brief and "4 findings" in brief
    assert "about 900 words" in detailed and "6 findings" in detailed


@pytest.mark.asyncio
async def test_write_report_passes_depth_and_notes_and_flags_the_length_cap():
    llm = scripted_llm(json.dumps(REPLY), finish_reason="length")
    result = await write_report("LoRA", "brief", ["note one [1]", "note two [2]"], llm, cli=False)
    assert "about 450 words" in llm.calls[0] and "note two [2]" in llm.calls[0]
    assert result.flags == ["writer_truncated"]
    assert result.to_state()["flags"] == ["writer_truncated"]


@pytest.mark.asyncio
async def test_no_notes_means_no_llm_call():
    llm = scripted_llm()
    result = await write_report("LoRA", "brief", [], llm, cli=False)
    assert llm.calls == [] and result.report == NO_NOTES_REPORT and result.flags == ["no_research_notes"]


@pytest.mark.asyncio
async def test_structured_output_path_and_its_fallback(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    import app.config as config
    from app.agents.writer import WriterOutput

    monkeypatch.setattr(config, "_structured_ok", True)

    def structured_llm(reply):
        llm = scripted_llm(json.dumps(REPLY))

        def with_structured_output(schema, method=None, include_raw=False):
            assert schema is WriterOutput and method == "json_schema" and include_raw
            return RunnableLambda(lambda _: reply() if callable(reply) else reply)

        llm.with_structured_output = with_structured_output
        return llm

    ok = structured_llm({"raw": AIMessage(content="{}"), "parsed": WriterOutput(**REPLY), "parsing_error": None})
    result = await write_report("LoRA", "brief", ["n [1]"], ok, cli=False, structured=True)
    assert result.flags == [] and len(result.key_findings) == 2 and ok.calls == []

    cut = {"raw": AIMessage(content=json.dumps(REPLY)[:150], response_metadata={"finish_reason": "length"}),
           "parsed": None, "parsing_error": "eof"}
    result = await write_report("LoRA", "brief", ["n [1]"], structured_llm(cut), cli=False, structured=True)
    assert "writer_truncated" in result.flags

    def unsupported():
        raise ValueError("400: response_format json_schema is not supported")

    failing = structured_llm(unsupported)
    result = await write_report("LoRA", "brief", ["n [1]"], failing, cli=False, structured=True)
    assert result.flags == [] and len(failing.calls) == 1  # fell back to the JSON prompt
    assert config.use_structured_output(cli=False) is False  # and will not try again this process
