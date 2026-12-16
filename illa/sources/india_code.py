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

# "302. Punishment for murder.—Whoever ..." and variants with en/em dashes or
# ".-". A long title can wrap over up to three lines before the dash. A
# section inserted by amendment may open with a bracket: "[31D. Saving ...—".
_NUM = r"(?m)^[ \t]*\[?(?P<num>\d{1,3}[A-Z]{0,2})\.[ \t]*"
_MARK = r"(?:⟦\d+\.\d+⟧)?"
SECTION_HEADING = re.compile(
    _NUM + r"(?P<title>[^\n]{3,200}?(?:(?<![.\]])\n[^\n]{1,160}?){0,2})"
    r"(?:\.?[ \t]*[—–]{1,2}|\.[ \t]*-{1,2})[ \t]*(?P<rest>.*)$"
)
# Omitted or repealed sections keep their number with the old heading in
# brackets: "13. [Definition of “Queen”.] Omitted by the A. O. 1950.",
# "2A. ⟦33.3⟧[[Sikkim to be associated with the Union.] Omitted by ...",
# or just "[238. Omitted.]".
OMITTED_HEADING = re.compile(
    _NUM + _MARK + r"\[{1,2}(?P<title>[^\]\n—–]{3,200}(?:\n[^\]\n—–]{1,200})?)\][ \t]*\.?(?P<rest>.*)$"
)
OMITTED_BARE = re.compile(_NUM + r"(?P<title>Omitted|Repealed)\.?\][ \t]*\.?(?P<rest>.*)$")


@dataclass
class _Heading:
    num: str
    title: str
    rest: str
    start: int
    end: int

    def group(self, name: str) -> str:
        return getattr(self, name)


def _headings(text: str) -> list[_Heading]:
    found = {}
    for rx in (OMITTED_BARE, OMITTED_HEADING, SECTION_HEADING):
        for m in rx.finditer(text):
            found.setdefault(m.start(), _Heading(m.group("num"), m.group("title"), m.group("rest"), m.start(), m.end()))
    return [found[k] for k in sorted(found)]
CHAPTER_HEADING = re.compile(r"(?m)^\s*CHAPTER\s+(?P<num>[IVXLC]+[A-Z]?)\s*$")


@dataclass
class ParsedSection:
    number: str
    title: str
    text: str
    chapter: str | None = None
    start: int = -1  # offset of the heading in the parsed text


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
    contents) is skipped. Section numbers must rise through the Act, so the
    headings kept are the longest strictly increasing run of numbers. This
    drops matches from the table of contents and from cross-references or
    footnotes that happen to start a line, even when one of them carries a
    large number (a greedy "not smaller than the previous" rule would let a
    stray "468." early on swallow every later section).
    """
    chapters = _chapters(text)
    matches = _headings(text)
    # The arrangement-of-sections table can repeat the headings, so try each
    # "1." heading as the start and keep the longest run; on a tie the later
    # start wins, because the bodies follow the table.
    starts = [i for i, m in enumerate(matches) if m.group("num") == "1"] or [0]
    accepted: list[_Heading] = []
    for st in starts:
        run = _longest_increasing(matches[st:])
        if len(run) >= len(accepted):
            accepted = run
    for i, m in enumerate(accepted):
        end = accepted[i + 1].start if i + 1 < len(accepted) else len(text)
        body = (m.group("rest") + text[m.end:end]).strip()
        chapter = None
        for pos, num in chapters:
            if pos < m.start:
                chapter = num
        yield ParsedSection(
            number=m.group("num"),
            title=re.sub(r"\s+", " ", m.group("title")).strip().rstrip("."),
            text=_clean(body),
            chapter=chapter,
            start=m.start,
        )


def _longest_increasing(matches: list[_Heading]) -> list[_Heading]:
    """Longest subsequence with strictly increasing section numbers (O(n log n))."""
    import bisect

    keys = [_num_key(m.group("num")) for m in matches]
    tails: list[tuple[int, str]] = []
    tail_idx: list[int] = []
    prev: list[int] = [-1] * len(keys)
    for i, k in enumerate(keys):
        j = bisect.bisect_left(tails, k)
        if j == len(tails):
            tails.append(k)
            tail_idx.append(i)
        else:
            tails[j] = k
            tail_idx[j] = i
        prev[i] = tail_idx[j - 1] if j else -1
    out: list[int] = []
    i = tail_idx[-1] if tail_idx else -1
    while i != -1:
        out.append(i)
        i = prev[i]
    return [matches[i] for i in reversed(out)]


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
