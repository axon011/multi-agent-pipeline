"""Evidence fetching: turn search results into passages a claim can be checked against.

    fetch.py    polite HTTP fetch (robots.txt, 3 s, 2 MB, 2 per host, day cache)
    extract.py  HTML and PDF to text with headings
    chunk.py    ~500-character passages that keep URL, heading and offsets
    rank.py     BM25 of passages against the question
    gather.py   which source gets which escalation
"""
from app.evidence.gather import gather_evidence

__all__ = ["gather_evidence"]
