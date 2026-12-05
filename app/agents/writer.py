"""Writer: one LLM call turns the research notes into the report.

The reply is a JSON object with four fields (summary, key findings,
analysis, conclusion). Code assembles the Markdown report from them
(`compose_report`), so the layout is fixed by code and the summary and key
findings shown in the API are the writer's own fields, not text scraped
back out of Markdown.

If the reply hit the output-token cap the run is flagged `writer_truncated`
and whatever fields arrived complete are kept (`salvage_fields`). If the
reply is not JSON at all it is used as Markdown and scraped
(`writer_unstructured`).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from app.config import worker_model_label
from app.models.schemas import PipelineState
from app.observability import observe, trace_llm, update_current

logger = logging.getLogger(__name__)

# What "depth" means for the writer. The word target is a prompt instruction;
# the measured length is in the README.
DEPTH_TARGETS = {
    "brief": {"words": 450, "findings": 4, "paragraphs": "2"},
    "detailed": {"words": 900, "findings": 6, "paragraphs": "3 to 4"},
}
NO_NOTES_REPORT = "_(research phase returned no notes)_"


class WriterOutput(BaseModel):
    summary: str = Field(description="2-3 sentence overview")
    key_findings: list[str] = Field(description="one sentence each, with its [N] citations")
    analysis: str = Field(description="paragraphs separated by a blank line, with [N] citations")
    conclusion: str = Field(description="one paragraph")


@dataclass
class WriterResult:
    report: str
    summary: str
    key_findings: list[str]
    flags: list[str] = field(default_factory=list)

    def to_state(self) -> dict:
        delta: dict = {"report": self.report, "summary": self.summary, "key_findings": self.key_findings}
        if self.flags:
            delta["flags"] = list(self.flags)
        return delta


def depth_target(depth: str) -> dict:
    return DEPTH_TARGETS.get(depth, DEPTH_TARGETS["detailed"])


def writer_instructions(depth: str) -> str:
    """The writing rules and the reply schema. Shared with the CrewAI writer task."""
    target = depth_target(depth)
    return (
        "Turn the research notes into a report of about "
        f"{target['words']} words in total.\n"
        "Reply with a JSON object only, no prose around it, using exactly these keys:\n"
        '{"summary": "<2-3 sentence overview>", '
        f'"key_findings": ["<one sentence with its [N] citations>", "... {target["findings"]} findings"], '
        f'"analysis": "<{target["paragraphs"]} paragraphs separated by \\n\\n>", '
        '"conclusion": "<one paragraph>"}\n'
        "Rules:\n"
        "- Every sentence in key_findings and analysis ends with the [N] citation(s) it has in the notes.\n"
        "- Keep numbers, dates and names exactly as the notes state them.\n"
        "- Do not invent citations and do not add facts the notes do not contain. "
        "If the notes do not cover something, leave it out."
    )


WRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a professional technical writer.\n{instructions}"),
    ("user", "Topic: {topic}\n\nResearch Notes:\n{notes}\n\nReturn the JSON object now."),
])


def compose_report(out: WriterOutput) -> str:
    findings = "\n".join(f"- {f}" for f in out.key_findings)
    return (
        f"## Executive Summary\n{out.summary.strip()}\n\n"
        f"## Key Findings\n{findings}\n\n"
        f"## Detailed Analysis\n{out.analysis.strip()}\n\n"
        f"## Conclusion\n{out.conclusion.strip()}"
    )


def hit_length_cap(response) -> bool:
    """True when the provider stopped the reply at the output-token cap."""
    meta = getattr(response, "response_metadata", None) or {}
    reason = str(meta.get("finish_reason") or meta.get("stop_reason") or "").lower()
    return reason in ("length", "max_tokens")


def _clean_findings(findings: list) -> list[str]:
    cleaned = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", str(f)).strip() for f in findings]
    return [f for f in cleaned if f]


def parse_writer_reply(raw: str) -> WriterOutput | None:
    """The reply as WriterOutput, or None when it is not the JSON object asked for."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        data["key_findings"] = _clean_findings(data.get("key_findings") or [])
        out = WriterOutput(**data)
    except (json.JSONDecodeError, ValidationError, TypeError, AttributeError):
        return None
    return out if out.summary.strip() and out.analysis.strip() else None


_STRING = r'"((?:[^"\\]|\\.)*)"'


def _unescape(value: str) -> str:
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value.replace("\\n", "\n").replace('\\"', '"')


def salvage_fields(raw: str) -> WriterOutput | None:
    """Recover the fields of a JSON reply that was cut off mid-way.

    Complete string values are kept. The field being written when the cap hit
    is kept up to its last full sentence.
    """
    fields: dict = {"summary": "", "key_findings": [], "analysis": "", "conclusion": ""}
    for key in ("summary", "analysis", "conclusion"):
        done = re.search(rf'"{key}"\s*:\s*{_STRING}', raw, re.S)
        if done:
            fields[key] = _unescape(done.group(1))
            continue
        cut = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)\Z', raw, re.S)
        if cut:
            text = _unescape(cut.group(1).rstrip("\\"))
            last_stop = max(text.rfind(". "), text.rfind(".\n"), text.rfind("]."))
            fields[key] = text[: last_stop + 1] if last_stop > 0 else ""
    array = re.search(r'"key_findings"\s*:\s*\[', raw)
    if array:
        # Walk the complete strings one by one. A "]" inside a string (a [1]
        # citation) must not end the array, so no regex over the whole list.
        item = re.compile(rf"\s*,?\s*{_STRING}", re.S)
        pos, found = array.end(), []
        while match := item.match(raw, pos):
            found.append(_unescape(match.group(1)))
            pos = match.end()
        fields["key_findings"] = _clean_findings(found)
    if not fields["summary"] and not fields["key_findings"]:
        return None
    return WriterOutput(**fields)


# Fallback only: used when the writer's reply was not the JSON object.
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+(.+)$")


def scrape_key_findings(report: str, max_findings: int = 7) -> list[str]:
    """Pull bullet points out of a Markdown report, preferring a Key Findings section."""
    findings: list[str] = []
    in_findings_section = False
    for line in report.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^#{1,4}\s*key findings", stripped, re.IGNORECASE):
            in_findings_section = True
            continue
        if stripped.startswith("#"):
            if in_findings_section and findings:
                break
            in_findings_section = False
        match = _BULLET_RE.match(line)
        if match:
            text = match.group(1).strip().strip("*_`")
            if len(text) > 20:  # skip tiny bullets like single words
                findings.append(text)
    return findings[:max_findings]


def scrape_summary(report: str, max_chars: int = 400) -> str:
    """Take the first meaningful paragraph as the summary."""
    for paragraph in (p.strip() for p in report.split("\n\n") if p.strip()):
        clean = "\n".join(line for line in paragraph.splitlines() if not line.startswith("#")).strip()
        if len(clean) >= 60 and not clean.startswith(("**Executive", "Author")):
            return clean[:max_chars] + ("…" if len(clean) > max_chars else "")
    return report[:max_chars]


def result_from_reply(raw: str, truncated: bool = False) -> WriterResult:
    """Build the report from the writer's raw reply. Shared by both engines."""
    flags = ["writer_truncated"] if truncated else []
    out = parse_writer_reply(raw)
    if out is None and truncated:
        out = salvage_fields(raw)
    if out is not None:
        return WriterResult(compose_report(out), out.summary.strip(), out.key_findings, flags)
    logger.warning("writer reply was not the JSON object; using it as Markdown")
    report = (raw or "").strip()
    return WriterResult(
        report, scrape_summary(report), scrape_key_findings(report), [*flags, "writer_unstructured"]
    )


async def write_report(topic: str, depth: str, notes: list[str], llm, *, cli: bool, structured: bool = False) -> WriterResult:
    from app.config import acall, structured_output_failed
    from app.usage import TokenBudgetExceeded

    notes_text = "\n\n".join(n for n in notes if n.strip())
    if not notes_text.strip():
        # Nothing was found: do not pay for a call that can only write from memory.
        return WriterResult(NO_NOTES_REPORT, "No evidence was found for this topic.", [], ["no_research_notes"])

    payload = {"topic": topic, "notes": notes_text, "instructions": writer_instructions(depth)}
    if structured:
        try:
            chain = WRITE_PROMPT | llm.with_structured_output(WriterOutput, method="json_schema", include_raw=True)
            reply = await acall(chain, payload, cli=cli)
            truncated = hit_length_cap(reply.get("raw"))
            parsed = reply.get("parsed")
            if parsed is not None and not truncated:
                parsed.key_findings = _clean_findings(parsed.key_findings)
                return WriterResult(compose_report(parsed), parsed.summary.strip(), parsed.key_findings)
            raw = getattr(reply.get("raw"), "content", "") or ""
            return result_from_reply(raw if isinstance(raw, str) else str(raw), truncated)
        except TokenBudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - provider without JSON-schema support
            structured_output_failed()
            logger.warning("writer structured output failed, using the JSON prompt: %r", exc)

    response = await acall(WRITE_PROMPT | llm, payload, cli=cli)
    update_current(output=response.content)
    return result_from_reply(response.content, hit_length_cap(response))


@observe(name="writer", as_type="agent", capture_input=False, capture_output=False)
async def run_writer(state: PipelineState) -> dict:
    from app.config import get_llm, use_structured_output, worker_uses_cli

    cli = worker_uses_cli()
    notes = state.get("research_notes", []) or []
    with trace_llm(
        "writer.compose",
        model=worker_model_label(),
        input={"topic": state["topic"], "note_count": len(notes), "depth": state.get("depth")},
    ):
        result = await write_report(
            state["topic"],
            state.get("depth", "detailed"),
            notes,
            get_llm(temperature=0.5, role="long"),
            cli=cli,
            structured=use_structured_output(cli),
        )
    return result.to_state()
