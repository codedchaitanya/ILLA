"""India Code / eGazette statute ingestion.

India Code (https://www.indiacode.nic.in) publishes the current consolidated
text of central Acts as PDFs. eGazette publishes the original notifications and
amendments. This module turns an Act's extracted text into section records
that feed the point-in-time statute store (``illa.law.store``).

Only the parsing is done here. Downloading is left to ``scripts/`` so that the
parser can be tested offline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterator

from illa.provenance import Provenance

# "302. Punishment for murder.—Whoever ..." and variants with en/em dashes or "-".
SECTION_HEADING = re.compile(
    r"(?m)^\s*(?P<num>\d{1,3}[A-Z]{0,2})\.\s+(?P<title>[^\n]{3,200}?)\.?\s*[—–-]{1,2}\s*(?P<rest>.*)$"
)
CHAPTER_HEADING = re.compile(r"(?m)^\s*CHAPTER\s+(?P<num>[IVXLC]+[A-Z]?)\s*$")


@dataclass
class ParsedSection:
    number: str
    title: str
    text: str
    chapter: str | None = None


@dataclass
class ParsedAct:
    act_id: str
    name: str
    sections: list[ParsedSection] = field(default_factory=list)

    def section(self, number: str) -> ParsedSection | None:
        for s in self.sections:
            if s.number == number:
                return s
        return None


def _chapters(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group("num")) for m in CHAPTER_HEADING.finditer(text)]


def iter_sections(text: str) -> Iterator[ParsedSection]:
    """Split the body text of an Act into sections.

    The text before the first section heading (long title, preamble, table of
    contents) is skipped. A heading is accepted only if its number is not
    smaller than the previous one, which drops matches from the table of
    contents and cross-references that happen to start a line.
    """
    chapters = _chapters(text)
    matches = list(SECTION_HEADING.finditer(text))
    # The arrangement-of-sections table repeats the headings; real section
    # bodies start at the last occurrence of section "1." heading.
    starts = [i for i, m in enumerate(matches) if m.group("num") == "1"]
    if starts:
        matches = matches[starts[-1]:]
    prev_key: tuple[int, str] | None = None
    accepted: list[re.Match[str]] = []
    for m in matches:
        key = _num_key(m.group("num"))
        if prev_key is not None and key < prev_key:
            continue
        accepted.append(m)
        prev_key = key
    for i, m in enumerate(accepted):
        end = accepted[i + 1].start() if i + 1 < len(accepted) else len(text)
        body = (m.group("rest") + text[m.end():end]).strip()
        chapter = None
        for pos, num in chapters:
            if pos < m.start():
                chapter = num
        yield ParsedSection(
            number=m.group("num"),
            title=m.group("title").strip().rstrip("."),
            text=_clean(body),
            chapter=chapter,
        )


def _num_key(num: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([A-Z]*)", num)
    assert m
    return int(m.group(1)), m.group(2)


def _clean(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def parse_act(act_id: str, name: str, text: str) -> ParsedAct:
    return ParsedAct(act_id=act_id, name=name, sections=list(iter_sections(text)))


def to_section_versions(
    act: ParsedAct, valid_from: date, url: str, source: str = "india_code"
) -> list[dict]:
    """Records for ``StatuteStore.add_version``; one per section."""
    prov = Provenance.for_source(source, url)
    return [
        {
            "act": act.act_id,
            "section": s.number,
            "title": s.title,
            "text": s.text,
            "valid_from": valid_from,
            "valid_to": None,
            "source": prov,
        }
        for s in act.sections
    ]
