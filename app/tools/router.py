"""Source routing: which sources to search for a question, and with what query.

Two signals are combined ("fusion"):

1. The planner's intent gives each source a prior from a plain table
   (`INTENT_TABLE`): rank 1 = 1.0, rank 2 = 0.7, rank 3 = 0.5.
2. A keyword score (`keyword_scores`): stemmed, typo-tolerant matches against
   a keyword list per source. Question words count fully, topic words at 0.3.

A source is picked when its total is at least 1.0. DuckDuckGo is always
picked. At most 3 sources. When the planner gave no intent (its JSON failed),
the keyword score decides alone.

No LLM call and no dependency beyond the standard library.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

ALL_SOURCES = ["arxiv", "wikipedia", "github", "hackernews", "duckduckgo"]
API_SOURCES = ("arxiv", "wikipedia", "github", "hackernews")

# intent -> sources in order of preference. regulation and cost have no
# dedicated source yet (a legal source is a planned next step).
INTENT_TABLE: dict[str, list[str]] = {
    "paper": ["arxiv", "wikipedia", "duckduckgo"],
    "definition": ["wikipedia", "arxiv", "duckduckgo"],
    "code": ["github", "duckduckgo"],
    "docs": ["duckduckgo"],
    "how-to": ["duckduckgo", "arxiv"],
    "news": ["hackernews", "duckduckgo"],
    "comparison": ["duckduckgo", "arxiv", "hackernews"],
    "regulation": ["duckduckgo", "wikipedia"],
    "cost": ["duckduckgo", "arxiv"],
}
PRIOR = (1.0, 0.7, 0.5)

# Multi-word phrases are matched on the normalised text, single words by stem
# with a fuzzy fallback. The value is the weight of a hit.
KEYWORDS: dict[str, dict[str, float]] = {
    "arxiv": {
        "paper": 1, "research": 0.6, "study": 0.8, "studies": 0.8, "peer reviewed": 1,
        "state of the art": 1, "sota": 1, "benchmark": 1, "evaluation": 0.8, "evaluate": 0.6,
        "metric": 0.8, "accuracy": 0.8, "perplexity": 1, "ablation": 1, "algorithm": 1,
        "architecture": 0.8, "transformer": 1, "neural": 1, "embedding": 1, "attention": 0.8,
        "fine tuning": 1, "quantization": 1, "quantisation": 1, "mixture of experts": 1,
        "retrieval": 0.6, "hallucination": 0.8, "latency": 0.6, "energy": 0.6, "inference": 0.6,
        "rct": 1, "systematic review": 1, "cohort": 1, "error rate": 0.8,
    },
    "wikipedia": {
        "what is": 1, "what are": 0.6, "define": 1, "definition": 1, "explain": 0.8,
        "concept": 0.8, "overview": 0.8, "history": 1, "who is": 1, "who was": 1,
        "core architecture": 0.6, "component": 0.5, "regulation": 0.6, "act": 0.4, "gdpr": 0.8,
    },
    "github": {
        "library": 1, "libraries": 1, "framework": 0.8, "sdk": 1, "repo": 1, "repository": 1,
        "open source": 1, "implementation": 0.8, "implement": 0.8, "code": 0.8, "package": 1,
        "client": 0.6, "driver": 0.8, "python": 0.5, "llama cpp": 1, "toolkit": 1,
    },
    "hackernews": {
        "latest": 1, "trend": 1, "news": 1, "opinion": 1, "discussion": 1, "recent": 0.8,
        "emerging": 1, "experience": 0.6, "in production": 0.6, "startup": 0.8,
    },
}
# Two or more of these mark a legal question, where code and discussion
# sources are a poor fit.
LEGAL = {
    "act", "gdpr", "regulation", "directive", "article", "annex", "bafin", "marisk",
    "dora", "mdr", "compliance", "legal", "lawful", "obligation", "dpia", "conformity",
    "outsourcing", "notified", "contract",
}

# shortcut: weights, threshold and keyword lists were tuned on 51 benchmark questions and
# checked once on 8 held-out topics. upgrade: when the hand-labelled routing set (~30
# questions) exists, fit them on it and re-run eval/search_eval.py.
Q_WEIGHT, TOPIC_WEIGHT, THRESHOLD = 1.0, 0.3, 1.0
FUZZY_MIN = 0.88
MAX_SOURCES = 3

_SOURCE_REASONS = {
    "arxiv": "academic papers",
    "wikipedia": "concept definition",
    "github": "code/tools",
    "hackernews": "trends/discussion",
    "duckduckgo": "general web",
}


def normalise(text: str) -> str:
    text = text.lower().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """Light suffix stripping, so "benchmarks" matches "benchmark"."""
    for suffix in ("ings", "ing", "ies", "es", "s", "ed"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


_LEGAL_STEMS = {stem(w) for w in LEGAL}


def _word_match(keyword: str, words: list[str]) -> bool:
    target = stem(keyword)
    for word in words:
        candidate = stem(word)
        if candidate == target:
            return True
        # Fuzzy only for longer words: short ones collide ("act" ~ "art").
        if len(target) >= 6 and SequenceMatcher(None, candidate, target).ratio() >= FUZZY_MIN:
            return True
    return False


def keyword_hits(text: str) -> dict[str, dict[str, float]]:
    """Per source, the keywords found in `text` with their weights."""
    norm = normalise(text)
    words = norm.split()
    hits: dict[str, dict[str, float]] = {}
    for source, keywords in KEYWORDS.items():
        found = {}
        for keyword, weight in keywords.items():
            hit = (f" {keyword} " in f" {norm} ") if " " in keyword else _word_match(keyword, words)
            if hit:
                found[keyword] = weight
        hits[source] = found
    return hits


def is_legal(text: str) -> bool:
    return sum(1 for w in normalise(text).split() if stem(w) in _LEGAL_STEMS) >= 2


def keyword_scores(text: str) -> dict[str, float]:
    scores = {source: float(sum(found.values())) for source, found in keyword_hits(text).items()}
    if is_legal(text):
        scores["github"] = 0.0
        scores["hackernews"] = 0.0
        scores["wikipedia"] += 0.5
    return scores


@dataclass
class Routing:
    sources: list[str]
    reasons: dict[str, str] = field(default_factory=dict)  # source -> why it was picked
    scores: dict[str, float] = field(default_factory=dict)
    mode: str = "keyword"  # fusion | keyword


def _keyword_reason(source: str, question: str, topic: str | None) -> str:
    found = list(keyword_hits(question)[source])
    from_topic = [k for k in keyword_hits(topic or "")[source] if k not in found]
    parts = []
    if found:
        parts.append("question words: " + ", ".join(found[:4]))
    if from_topic:
        parts.append("topic words: " + ", ".join(from_topic[:3]))
    if source == "wikipedia" and is_legal(question):
        parts.append("legal question")
    return "; ".join(parts)


def route(question: str, topic: str | None = None, intent: str | None = None) -> Routing:
    """Pick the sources for one question. See the module docstring for the rule."""
    q_scores = keyword_scores(question)
    t_scores = keyword_scores(topic or "")
    scores = {s: Q_WEIGHT * q_scores[s] + TOPIC_WEIGHT * t_scores[s] for s in q_scores}
    table = INTENT_TABLE.get(intent or "")
    reasons: dict[str, str] = {}

    if table is None:
        ranked = [s for s, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v >= THRESHOLD]
        chosen = ranked[: MAX_SOURCES - 1]
        for source in chosen:
            reasons[source] = f"keyword score {scores[source]:.1f} ({_keyword_reason(source, question, topic)})"
        if not chosen:
            chosen = ["wikipedia"]
            reasons["wikipedia"] = "fallback: no keyword matched another source"
        chosen.append("duckduckgo")
        reasons["duckduckgo"] = "always included"
        return Routing(chosen, reasons, {s: round(v, 2) for s, v in scores.items()}, "keyword")

    for rank, source in enumerate(table):
        prior = PRIOR[min(rank, len(PRIOR) - 1)]
        if source != "duckduckgo":
            keyword_part = scores.get(source, 0.0)
            scores[source] = keyword_part + prior
            reasons[source] = f"intent {intent} rank {rank + 1} ({prior:.1f})" + (
                f" + keyword score {keyword_part:.1f}" if keyword_part else ""
            )
    ranked = [s for s, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v >= THRESHOLD]
    chosen = ["duckduckgo"] + ranked[: MAX_SOURCES - 1]
    for source in chosen:
        if source == "duckduckgo":
            reasons[source] = "always included"
        elif source not in reasons:
            reasons[source] = f"keyword score {scores[source]:.1f} ({_keyword_reason(source, question, topic)})"
    reasons = {s: reasons[s] for s in chosen}
    return Routing(chosen, reasons, {s: round(v, 2) for s, v in scores.items()}, "fusion")


def route_sources(
    query: str,
    topic: str | None = None,
    always_include_web: bool = True,
    intent: str | None = None,
) -> list[str]:
    """The picked source names only. Kept for callers that need no reasons."""
    sources = route(query, topic, intent).sources
    if not always_include_web:
        sources = [s for s in sources if s != "duckduckgo"] or ["wikipedia"]
    return sources


def next_source(tried: list[str], question: str, topic: str | None, intent: str | None) -> str | None:
    """The next source to try when the evidence for a question is thin.

    Follows the intent table first, then the best remaining keyword score.
    """
    for source in INTENT_TABLE.get(intent or "", []):
        if source not in tried:
            return source
    q_scores, t_scores = keyword_scores(question), keyword_scores(topic or "")
    rest = sorted(
        ((Q_WEIGHT * q_scores[s] + TOPIC_WEIGHT * t_scores[s], s) for s in API_SOURCES if s not in tried),
        reverse=True,
    )
    return rest[0][1] if rest else None


def explain_routing(query: str, sources: list[str], reasons: dict[str, str] | None = None) -> str:
    """Human-readable explanation of why these sources were picked."""
    reasons = reasons or {}
    return ", ".join(f"{s} ({reasons.get(s) or _SOURCE_REASONS.get(s, '?')})" for s in sources)


# ── queries ──────────────────────────────────────────────────────────────────

_STOP = set(
    """a an the and or of to in on for with without by from at as is are was were be been being do does did
how what which when where why who whom whose can could should would will shall may might must under over between
versus vs than then that this these those it its their there here into onto about across each per such any all
both either neither not no yes if else also only just more most less least very much many few several some
exist exists existing differ different difference specifically e g eg i ie use used using get make way ways""".split()
)
# arXiv answers HTTP 400 to long queries. Wikipedia and GitHub return nothing for sentences.
MAX_QUERY_WORDS = {"arxiv": 7, "wikipedia": 4, "github": 5, "hackernews": 5}


def keywords(question: str, k: int = 7) -> str:
    """Keyword query built in code: drop stop words and question words, keep the first k content words."""
    text = re.sub(r"^\s*\d+[.)]\s*", "", question)
    text = re.sub(r"[*_`#]", "", text)
    out: list[str] = []
    seen: set[str] = set()
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9.+\-]*", text):
        lower = word.lower().strip(".-")
        if (len(lower) < 3 and not word.isupper()) or lower in _STOP or lower in seen:
            continue
        seen.add(lower)
        out.append(word.strip(".-"))
        if len(out) >= k:
            break
    return " ".join(out)


def build_queries(question: str, sources: list[str], planned: dict[str, str] | None = None) -> dict[str, str]:
    """One query per chosen source.

    DuckDuckGo gets a natural sentence (the planner's `web` query, else the
    question). The APIs get keywords (the planner's, else `keywords()`),
    capped per source.
    """
    planned = planned or {}
    queries: dict[str, str] = {}
    for source in sources:
        if source == "duckduckgo":
            queries[source] = planned.get("web") or question
            continue
        cap = MAX_QUERY_WORDS.get(source, 7)
        query = planned.get(source) or keywords(question, cap)
        queries[source] = " ".join(query.split()[:cap])
    return queries
