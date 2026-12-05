import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator

Intent = Literal[
    "paper", "code", "docs", "news", "definition", "how-to", "comparison", "regulation", "cost"
]
# Keys of PlannedQuestion.queries. "web" is the DuckDuckGo query.
QUERY_KEYS = ("web", "arxiv", "wikipedia", "github", "hackernews")
MAX_QUESTION_CHARS = 180


class PlannedQuestion(BaseModel):
    """One research question from the planner, with what the router needs.

    Only `question` is validated strictly. The benchmark showed that strict
    caps on the minor fields rejected otherwise good plans, so those are
    trimmed in `app.agents.planner.normalise_item` instead.
    """

    question: str = Field(min_length=8, max_length=MAX_QUESTION_CHARS)
    intent: Intent | None = None  # None when the plan came from the numbered-line fallback
    entities: list[str] = Field(default_factory=list)
    freshness: Literal["any", "recent"] = "any"
    queries: dict[str, str] = Field(default_factory=dict)  # QUERY_KEYS -> one query string

    @field_validator("question")
    @classmethod
    def _one_line(cls, value: str) -> str:
        return " ".join(value.split())


class PipelineState(TypedDict, total=False):
    topic: str
    depth: str
    plan: list[str]  # question texts, in order (what the UI shows)
    plan_items: list[dict]  # PlannedQuestion dumps, same order as `plan`
    plan_mode: str  # structured | json | json_retry | numbered_fallback
    # One entry per research question, appended by the parallel question nodes.
    question_results: Annotated[list[dict], operator.add]
    research_notes: list[str]
    sources: list[dict]  # {"title", "url", "snippet", "evidence", "source", "passages"}
    routing: list[dict]  # per-question routing decisions
    research_failed: list[dict]  # {"question", "reason"}
    report: str
    summary: str
    key_findings: list[str]
    # Things a reader of the run should know: writer_truncated, repair_truncated,
    # critic_failed, planner_fallback, writer_unstructured, repair_skipped_budget.
    flags: Annotated[list[str], operator.add]
    use_opus_planner: bool  # if True, planner runs on Opus 4.6 instead of Sonnet
    # Critic state — None until critic runs. critique_iterations tracks
    # how many writer-repair passes have run so we cap the loop.
    critique: dict
    critique_iterations: int  # repair rounds done
    repair_decision: str  # set by the critic: "repair" or "end"
    enable_critic: bool


class Source(BaseModel):
    title: str
    url: str
    snippet: str = ""
    # The text the researcher and the critic were shown for this source:
    # ranked page passages when the page could be fetched, else the snippet.
    evidence: str = ""
    source: str = ""  # arxiv | wikipedia | github | hackernews | duckduckgo


class CritiqueVerdict(BaseModel):
    """Per-claim verdict from the Critic agent."""
    claim: str
    citation_indices: list[int] = Field(default_factory=list)
    # "unverified" only appears when the judge reply could not be read (critic_failed).
    verdict: Literal["supported", "partial", "unsupported", "no_citation", "unverified"]
    reason: str = ""
    quote: str = ""  # the evidence text the verdict rests on, when there is one
    # Which step of the verification cascade decided: missing_source, no_citation,
    # quote_match, missing_number, judge, quote_not_found, unverified.
    method: str = ""
    section: str = ""
    # For key findings with a number or date: "single source" or "N domains".
    corroboration: str = ""


class CritiqueReport(BaseModel):
    """Aggregate critique of the Writer's report."""
    # None when the critic could not produce a verdict for every claim.
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    status: Literal["ok", "critic_failed"] = "ok"
    verdicts: list[CritiqueVerdict] = Field(default_factory=list)
    repaired: bool = False
    iterations: int = 1
    judge_calls: int = 0  # LLM judge calls this critique needed (0 = code settled everything)

    @property
    def supported_count(self) -> int:
        return sum(1 for v in self.verdicts if v.verdict == "supported")

    @property
    def unsupported_count(self) -> int:
        return sum(1 for v in self.verdicts if v.verdict == "unsupported")

    def count(self, verdict: str) -> int:
        return sum(1 for v in self.verdicts if v.verdict == verdict)


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, description="Topic to research")
    depth: Literal["brief", "detailed"] = "detailed"
    use_opus_planner: bool = Field(
        default=False,
        description="Run the planner on Claude Opus 4.6 instead of Sonnet.",
    )
    engine: Literal["langgraph", "crew"] = Field(
        default="langgraph",
        description=(
            "Orchestration engine. 'langgraph' (default) uses the typed-state "
            "graph pipeline; 'crew' runs the same 3 roles via CrewAI Agents/Tasks."
        ),
    )
    enable_critic: bool = Field(
        default=True,
        description=(
            "Run the Critic agent after the Writer to verify citations and "
            "repair flagged sentences if the grounding score is low."
        ),
    )


class ResearchReport(BaseModel):
    topic: str
    summary: str
    key_findings: list[str]
    full_report: str
    sources: list[Source] = Field(default_factory=list)
    word_count: int
    critique: CritiqueReport | None = None
    flags: list[str] = Field(default_factory=list)
    failed_questions: list[dict] = Field(default_factory=list)
