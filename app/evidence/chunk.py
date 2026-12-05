"""Split extracted text into passages of about 500 characters.

A passage never crosses a heading, and it remembers where it came from: the
page URL, the heading above it, and its character offsets in the extracted
text, so `text[p.start:p.end]` is the passage. That is what lets a citation
point at an exact place in a page.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

TARGET_CHARS = 500
MAX_CHARS = 700  # a passage may grow to this to avoid splitting mid-sentence

_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.M)
_PARAGRAPH = re.compile(r"\S(?:.*?\S)?(?=\s*\n\s*\n|\s*\Z)", re.S)
_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s)|\Z)", re.S)


@dataclass
class Passage:
    url: str
    heading: str
    start: int
    end: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _units(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Paragraph spans in text[start:end]; paragraphs over MAX_CHARS are split into sentences."""
    spans: list[tuple[int, int]] = []
    for para in _PARAGRAPH.finditer(text, start, end):
        if para.end() - para.start() <= MAX_CHARS:
            spans.append((para.start(), para.end()))
            continue
        for sentence in _SENTENCE.finditer(text, para.start(), para.end()):
            a, b = sentence.start(), sentence.end()
            while b - a > MAX_CHARS:  # one very long "sentence" (a table, a list): hard cut
                cut = text.rfind(" ", a, a + MAX_CHARS)
                cut = cut if cut > a else a + MAX_CHARS
                spans.append((a, cut))
                a = cut + 1 if text[cut : cut + 1] == " " else cut
            if b > a:
                spans.append((a, b))
    return spans


def chunk(text: str, url: str = "") -> list[Passage]:
    passages: list[Passage] = []
    headings = list(_HEADING.finditer(text))
    # Sections: (heading text, body start, body end). Text before the first heading has none.
    sections = [("", 0, headings[0].start() if headings else len(text))]
    for i, h in enumerate(headings):
        body_end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        sections.append((h.group(1).strip(), h.end(), body_end))

    for heading, start, end in sections:
        current: tuple[int, int] | None = None
        for a, b in _units(text, start, end):
            if current is None:
                current = (a, b)
            elif b - current[0] <= MAX_CHARS and current[1] - current[0] < TARGET_CHARS:
                current = (current[0], b)
            else:
                passages.append(Passage(url, heading, current[0], current[1], text[current[0] : current[1]]))
                current = (a, b)
        if current is not None:
            passages.append(Passage(url, heading, current[0], current[1], text[current[0] : current[1]]))
    return passages
