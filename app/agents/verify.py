"""Verification cascade, the part that needs no LLM.

A claim is checked by the cheapest test that can settle it:

  step 0  the citation points at a source the model was shown   (critic.py)
  step 1  the claim's wording is found in the cited evidence     (best_quote)
  step 2  every number and name in the claim is in that quote,  (numbers_in, names_in)
          and both or neither of the two are negated            (is_negated)
  step 3  a local NLI model checks quote -> claim               (nli_verdict, a hook, not built yet)
  step 4  an LLM judge, only for what is still open             (critic.py)

`check_in_code` runs steps 1 and 2 and returns a verdict or None ("still
open"). `quote_in_evidence` is the check applied to the judge's quotes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from urllib.parse import urlsplit

from app.tools.router import _STOP, stem

# shortcut: both thresholds are set by reasoning, not fitted. upgrade: when the 50 hand-labelled
# claims exist, pick the values that maximise agreement with the labels and record the number.
QUOTE_RECALL_SUPPORTED = 0.75  # share of the claim's content words found in the quote
QUOTE_FUZZY_MIN = 0.85  # share of a judge quote that must match the evidence
MIN_QUOTE_CHARS = 20

_CITATION = re.compile(r"\[\d+\]")
_NUMBER = re.compile(r"(?<![A-Za-z\d])\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z0-9]+(?:[.\-'][A-Za-z0-9]+)*")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10",
}
# Negations decide meaning, so they are kept even though they are stop words.
_NEGATIONS = {"not", "no", "never", "without", "cannot", "neither", "nor", "none", "nobody", "nothing"}
# "no-code" is not a negation, so a word followed by a hyphen does not count.
_NEGATED = re.compile(rf"\b(?:{'|'.join(sorted(_NEGATIONS))})\b(?!-)|n['\u2019]t\b")
# Phrases that contain a negation word but do not negate the statement.
_NOT_A_NEGATION = re.compile(r"(?:\bnot|n['\u2019]t)\s+(?:only|just|merely)\b|\bor not\b|\bno\.\s*\d")


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def numbers_in(text: str, number_words: bool = False) -> set[str]:
    """Numbers and dates in a text, normalised: "10,000" -> "10000".

    With `number_words` (used for evidence), "three" also counts as "3", so a
    claim saying "3 times" is backed by a source saying "three times".
    """
    text = strip_citations(text)
    found = {m.group(0).replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}
    if number_words:
        found |= {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
    return {n for n in found if n}


def names_in(text: str) -> set[str]:
    """Names in a claim: acronyms and capitalised words that do not start the sentence."""
    words = _WORD.findall(strip_citations(text))
    names = set()
    for i, word in enumerate(words):
        if word.lower() in _STOP or len(word) < 2:
            continue
        if any(c.isupper() for c in word[1:]) or (i > 0 and word[0].isupper()):
            names.add(word.lower())
    return names


def content_tokens(text: str) -> list[str]:
    out = []
    for word in _WORD.findall(strip_citations(text).lower()):
        if word in _NEGATIONS or (word not in _STOP and len(word) > 1):
            out.append(stem(word))
    return out


# shortcut: looks for negation words anywhere in the text, not at what they negate, so two texts that
# each negate something else count as equal. upgrade: when a labelled claim passes that way, compare
# the negated words or build the NLI step.
def is_negated(text: str) -> bool:
    """True when the text contains a negation: not, n't, cannot, no, never, without, neither, nor, ..."""
    plain = re.sub(r"[*_`]", "", text.lower())  # "does **not**" is still a "not"
    return bool(_NEGATED.search(_NOT_A_NEGATION.sub(" ", plain)))


def _normalise(text: str) -> str:
    text = re.sub(r"[*_`#>]+", " ", strip_citations(text).lower())
    text = re.sub(r"[^a-z0-9%.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def best_quote(claim: str, evidence: str) -> tuple[str, float]:
    """The one or two adjacent evidence sentences that cover the claim best.

    Returns (quote, recall): recall is the share of the claim's content words
    that appear in the quote.
    """
    wanted = set(content_tokens(claim))
    sentences = [s.strip() for s in _SENTENCE_END.split(evidence) if s.strip()]
    if not wanted or not sentences:
        return "", 0.0
    best, best_recall = "", 0.0
    for i, sentence in enumerate(sentences):
        for window in (sentence, " ".join(sentences[i : i + 2])):
            recall = len(wanted & set(content_tokens(window))) / len(wanted)
            if recall > best_recall + 1e-9:
                best, best_recall = window, recall
    return best, best_recall


def quote_in_evidence(quote: str, evidence: str) -> bool:
    """True when `quote` appears in `evidence`, allowing small copy differences."""
    q, e = _normalise(quote), _normalise(evidence)
    if len(q) < MIN_QUOTE_CHARS:
        return False
    if q in e:
        return True
    blocks = SequenceMatcher(None, e, q, autojunk=False).get_matching_blocks()
    matched = sum(b.size for b in blocks if b.size >= 8)
    return matched / len(q) >= QUOTE_FUZZY_MIN


@dataclass
class CodeVerdict:
    verdict: str  # supported | unsupported
    method: str  # quote_match | missing_number
    quote: str
    reason: str


def check_in_code(claim: str, cited_evidence: list[str]) -> CodeVerdict | None:
    """Steps 1 and 2. None means the claim is still open and goes to the next step.

    A negation on one side only leaves the claim open: "improves" and "does not
    improve" share most of their words. It is not proof of a contradiction
    either, because the "not" may belong to another part of the sentence.
    """
    everything = "\n".join(cited_evidence)
    claim_numbers = numbers_in(claim)
    missing = sorted(claim_numbers - numbers_in(everything, number_words=True))
    if missing:
        return CodeVerdict(
            "unsupported", "missing_number", "",
            "not in the cited source: " + ", ".join(missing),
        )
    quote, recall = max((best_quote(claim, ev) for ev in cited_evidence), key=lambda pair: pair[1], default=("", 0.0))
    if (
        recall >= QUOTE_RECALL_SUPPORTED
        and claim_numbers <= numbers_in(quote, number_words=True)
        and names_in(claim) <= {w.lower() for w in _WORD.findall(quote)}
        and is_negated(claim) == is_negated(quote)
    ):
        return CodeVerdict("supported", "quote_match", quote, f"wording found in the cited source ({recall:.0%} of content words)")
    return None


def nli_verdict(claim: str, quote: str) -> str | None:
    """Step 3 hook: a small local NLI model deciding whether `quote` entails `claim`.

    Not built. Return "supported" or "unsupported" for a confident answer and
    None for the unsure middle band, which then goes to the LLM judge. Open
    question before building it: whether the model ships in the Cloud Run
    image (size and cold start are not measured) or runs in eval and CI only.
    """
    return None


def domain_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def corroboration(claim: str, sources: list[dict]) -> str:
    """For a claim with a number or date: how many independent domains state it.

    A domain counts when one of its sources holds every number of the claim
    and at least two of the claim's content words. Returns "single source",
    "N domains", or "" when the claim has no number.
    """
    numbers = numbers_in(claim)
    if not numbers:
        return ""
    wanted = set(content_tokens(claim)) - {stem(n) for n in numbers}
    domains = set()
    for source in sources:
        evidence = source.get("evidence") or source.get("snippet") or ""
        if numbers <= numbers_in(evidence, number_words=True) and len(wanted & set(content_tokens(evidence))) >= min(2, len(wanted)):
            domains.add(domain_of(source.get("url", "")))
    domains.discard("")
    if not domains:
        return ""
    return "single source" if len(domains) == 1 else f"{len(domains)} domains"
