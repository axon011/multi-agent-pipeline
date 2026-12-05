"""BM25 ranking of a page's passages against the question.

A small own implementation (about 30 lines of maths) instead of a
dependency: one page is a few dozen passages, so speed is no concern.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from app.evidence.chunk import Passage
from app.tools.router import _STOP, stem

K1, B = 1.5, 0.75
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def bm25_scores(query: str, documents: list[str]) -> list[float]:
    docs = [tokens(d) for d in documents]
    if not docs:
        return []
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    doc_freq = Counter(term for d in docs for term in set(d))
    n = len(docs)
    scores = []
    for doc in docs:
        counts = Counter(doc)
        score = 0.0
        for term in set(tokens(query)):
            tf = counts.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(doc) / avg_len))
        scores.append(score)
    return scores


def top_passages(query: str, passages: list[Passage], k: int = 3) -> list[Passage]:
    """The k passages that match the query best, best first. Passages sharing no query term are dropped."""
    scores = bm25_scores(query, [f"{p.heading} {p.text}" for p in passages])
    ranked = sorted(zip(scores, range(len(passages)), strict=True), key=lambda pair: (-pair[0], pair[1]))
    return [passages[i] for score, i in ranked[:k] if score > 0]
