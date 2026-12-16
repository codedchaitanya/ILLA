"""Rebuild earlier wordings of a section from its amendment footnotes.

India Code prints the text in force today with every amendment marked:
``⟦p.n⟧[new words]`` for words inserted or substituted, ``⟦p.n⟧* * *`` for
words omitted, each tied to a footnote such as

    Subs. by Act 22 of 2018, s. 4, for “shall not be less than seven years” (w.e.f. 21-4-2018).
    Ins. by Act 22 of 2018, s. 20 (w.e.f. 21-4-2018).
    The words “except the State of Jammu and Kashmir” omitted by Act 34 of 2019 ... (w.e.f. 31-10-2019).

Undoing the amendments newest first gives each earlier version and the date
range it was in force:

* substituted: the bracketed words go back to the quoted old words;
* inserted or added: the bracketed words are removed;
* omitted: the stars become the quoted old words.

A step stops the rebuild when the footnote does not say what the old words
were (e.g. "Clause (i) omitted by ..." or "subs. for the former section"),
when it has no w.e.f. date, or when the marker cannot be found. Versions
before that point are left out rather than guessed, and the reason is kept.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from itertools import groupby

from illa.sources.india_code_pdf import MARKER_TOKEN, Amendment, parse_footnote, strip_markers

_QUOTE = r"[“\"](?P<old>[^”\"]{1,3000})[”\"]"
_SUBS_FOR = re.compile(r"\bfor\s+(?:the\s+(?:words?|figures?|letters?|brackets?|marks?)[^“\"]{0,60}?)?" + _QUOTE, re.I)
_OMITTED_QUOTED = re.compile(r"^(?:the\s+)?(?:words?|figures?|letters?|brackets?|marks?)[^“\"]{0,60}?" + _QUOTE
                             + r"[^.]{0,20}\b(?:omitted|rep\.?|repealed)\b", re.I)
_COMPLEX = re.compile(r"\b(further|subsequently|earlier|not enforced|renumbered)\b", re.I)


@dataclass
class Version:
    text: str
    valid_from: date
    valid_to: date | None
    amended_by: str | None
    reconstructed: bool


@dataclass
class History:
    versions: list[Version]  # newest first
    complete_from: date | None  # earliest date the versions cover
    stopped: str | None = None  # why the rebuild stopped, if it did
    steps: list[str] = field(default_factory=list)


def action(note: str) -> str | None:
    n = note.lower()
    if _OMITTED_QUOTED.search(note) or re.match(r"^\s*(cl\.|clause|sub-section|the proviso|proviso|entry|item)?[^.]{0,40}\bomitted\b", n):
        return "omitted"
    if re.match(r"^\s*(subs?\.|substituted)", n) or " subs. by" in n[:60]:
        return "subs"
    if re.match(r"^\s*(ins\.|inserted|added)", n) or re.search(r"\b(ins\.|inserted|added) by\b", n[:80]):
        return "ins"
    if re.match(r"^\s*(rep\.|repealed|omitted)", n):
        return "omitted"
    return None


def _bracket_span(text: str, start: int) -> tuple[int, int] | None:
    """[start, end) of the bracketed words opening at ``text[start] == '['``."""
    if start >= len(text) or text[start] != "[":
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return start, i + 1
    return None


def _stars_span(text: str, start: int) -> tuple[int, int] | None:
    m = re.match(r"\s?\*(?:\s*\*)*", text[start:])
    return (start, start + m.end()) if m else None


def undo(text: str, marker: str, a: Amendment) -> tuple[str | None, str]:
    """Text before amendment ``a`` (marked ``⟦marker⟧``), or None and why not."""
    token = f"⟦{marker}⟧"
    pos = text.find(token)
    if pos < 0:
        return None, f"marker {marker} not in text"
    after = pos + len(token)
    kind = action(a.note)
    if _COMPLEX.search(a.note):
        return None, f"footnote describes several steps: {a.note[:120]}"
    if kind == "omitted":
        span = _stars_span(text, after)
        m = _OMITTED_QUOTED.search(a.note)
        if not span or not m:
            return None, f"omitted words not given: {a.note[:120]}"
        return text[:pos] + " " + m.group("old") + " " + text[span[1]:], "omitted"
    span = _bracket_span(text, after)
    if not span:
        return None, f"no bracketed words after marker {marker}"
    if kind == "ins":
        return text[:pos] + text[span[1]:], "inserted"
    if kind == "subs":
        m = _SUBS_FOR.search(a.note)
        if not m or len(_SUBS_FOR.findall(a.note)) > 1:
            return None, f"old words not given: {a.note[:120]}"
        return text[:pos] + m.group("old") + text[span[1]:], "substituted"
    return None, f"unknown amendment: {a.note[:120]}"


def tidy(text: str) -> str:
    text = strip_markers(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([,.;:])", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _year(a: Amendment) -> int | None:
    m = re.search(r"of (\d{4})", a.amending_act or "")
    return int(m.group(1)) if m else None


def build_history(marked_text: str, footnotes: dict[str, str], commenced: date,
                  repealed: date | None = None, inserted_marker: str | None = None) -> History:
    """All versions of one section that the footnotes allow.

    ``marked_text`` is the section text with ``⟦p.n⟧`` markers. If the whole
    section was inserted by an amendment (``inserted_marker``, the marker on
    its heading), it did not exist before that amendment's date.
    """
    markers = []
    for m in MARKER_TOKEN.finditer(marked_text):
        key = f"{m.group(1)}.{m.group(2)}"
        if key in footnotes and key not in markers:
            markers.append(key)
    amends = {k: parse_footnote(k, footnotes[k]) for k in markers}
    if inserted_marker and inserted_marker in footnotes:
        amends.setdefault(inserted_marker, parse_footnote(inserted_marker, footnotes[inserted_marker]))

    def in_window(a: Amendment) -> bool:
        return a.wef is not None and (repealed is None or a.wef < repealed)

    dated = sorted((k for k, a in amends.items() if in_window(a)), key=lambda k: amends[k].wef, reverse=True)
    undated = [a for k, a in amends.items() if a.wef is None]
    # An undated amendment by an Act of year Y was in force by the end of Y at
    # the latest; versions that contain it start no earlier than 1 January Y.
    floor = commenced
    years = [y for y in (_year(a) for a in undated) if y]
    if years:
        floor = max(floor, date(max(years), 1, 1))

    ins = amends.get(inserted_marker) if inserted_marker else None
    if ins and ins.wef:
        floor = max(floor, ins.wef)
    hist = History(versions=[], complete_from=None)
    if any(y >= 2016 for y in years):
        # We cannot place it in time, so only today's text is safe to give,
        # from the latest dated amendment on.
        d = amends[dated[0]].wef if dated else floor
        hist.versions.append(Version(tidy(marked_text), max(d, floor), repealed,
                                     amends[dated[0]].amending_act if dated else None, False))
        hist.complete_from = max(d, floor)
        hist.stopped = "an amendment since 2016 has no w.e.f. date"
        return hist

    text, upper = marked_text, repealed
    for d, keys in ((d, list(ks)) for d, ks in groupby(dated, key=lambda k: amends[k].wef)):
        if d <= floor:
            break  # older than the earliest date we can vouch for
        hist.versions.append(Version(tidy(text), d, upper, amends[keys[0]].amending_act, bool(hist.versions)))
        # Undo every amendment of this date, the last one in the text first,
        # so the brackets of the others still line up.
        prev = text
        for k in sorted(keys, key=lambda k: prev.find(f"⟦{k}⟧"), reverse=True):
            if k == inserted_marker:
                hist.complete_from = d
                hist.stopped = "inserted"  # the section did not exist before d
                return hist
            new, why = undo(prev, k, amends[k])
            if new is None:
                hist.complete_from = d
                hist.stopped = why
                return hist
            hist.steps.append(f"{d.isoformat()}: {why} ({amends[k].amending_act or 'unnamed'})")
            prev = new
        text, upper = prev, d
    hist.versions.append(Version(tidy(text), floor, upper, None, bool(hist.versions)))
    hist.complete_from = floor
    return hist
