"""Text and footnotes from India Code PDFs.

India Code typesets every consolidated Act the same way: body text in one font
size, amendment footnotes in a smaller size at the foot of each page, and a
superscript number in the body where each amendment applies, e.g.
``shall be punished with 1[imprisonment for life]`` with footnote
``1. Subs. by Act 26 of 1955, s. 117 and the Sch., for "transportation for life"
(w.e.f. 1-1-1956).`` A vertical "India Code" watermark is drawn in large
letters down the margin.

``extract`` returns the body text (watermark, page numbers and footnotes
removed) with each superscript turned into a marker ``⟦p.n⟧`` (page, number),
and the footnotes keyed the same way. ``illa.sources.india_code`` splits the
body into sections; ``attach_footnotes`` then moves the markers out of the
text and onto each section as a list of amendments, so the store can tell
which sections changed and when.
"""
from __future__ import annotations

import collections
import re
import statistics
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# Asterisks set in the Symbol font come through as private-use characters.
_SYMBOL_STAR = re.compile("[\uf02a]")
FOOTNOTE_START = re.compile(r"^\s*(\d{1,3})\.\s+\S")
PAGE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")
# A superscript footnote number sits right before "[" (text inserted or
# substituted) or "*" (text omitted), with no space.
MARKER = re.compile(r"(?<![\w.(])(\d{1,3})(?=\s?[\[*])")
MARKER_TOKEN = re.compile(r"⟦(\d+)\.(\d+)⟧")
WEF = re.compile(r"w\.\s*e\.\s*f\.?\s*(\d{1,2})\s*-\s*(\d{1,2})\s*-\s*(\d{4})", re.I)
AMENDING_ACT = re.compile(r"\b(?:Act|Regulation|Ordinance)\s+(?:No\.\s*)?(\d+)\s+of\s+(\d{4})"
                          r"|\bAct,\s*\d{4}\s*\((?:No\.\s*)?(\d+)\s+of\s+(\d{4})\)", re.I)
ACTION = re.compile(r"^\s*(Subs|Ins|Omitted|Rep|Added|The words|Renumbered|Cl\.|Clause|Sub-section)", re.I)


@dataclass
class PdfText:
    body: str
    footnotes: dict[str, str]  # "page.n" -> footnote text
    pages: int
    body_size: int


@dataclass
class Amendment:
    marker: str
    note: str
    amending_act: str | None = None
    wef: date | None = None
    kind: str | None = None

    def as_dict(self) -> dict:
        return {"note": self.note, "amending_act": self.amending_act,
                "wef": self.wef.isoformat() if self.wef else None, "kind": self.kind}


@dataclass
class SectionAmendments:
    text: str
    amendments: list[Amendment] = field(default_factory=list)


def _body_size(pdf) -> int:
    c: collections.Counter[int] = collections.Counter()
    for pg in pdf.pages:
        for ch in pg.chars:
            if ch.get("upright", True) and ch["text"].strip():
                c[round(ch["size"])] += 1
    return c.most_common(1)[0][0]


def extract(path: str | Path) -> PdfText:
    import pdfplumber

    body_lines: list[str] = []
    footnotes: dict[str, str] = {}
    with pdfplumber.open(str(path)) as pdf:
        size = _body_size(pdf)
        for pno, pg in enumerate(pdf.pages, start=1):
            # Drop the margin watermark (large or rotated letters).
            page = pg.filter(lambda o: o.get("object_type") != "char"
                             or (o.get("upright", True) and round(o["size"]) <= size + 2))
            lines = page.extract_text_lines(return_chars=True, y_tolerance=4)
            if lines and PAGE_NUMBER.match(lines[-1]["text"]):
                lines = lines[:-1]
            sizes = [statistics.median(round(c["size"], 1) for c in ln["chars"]) for ln in lines]
            # A few pages are set a point smaller throughout (Evidence Act
            # s.114A-117); footnotes are measured against the page's own size.
            pc = collections.Counter(round(c["size"]) for c in page.chars if c["text"].strip())
            psize = pc.most_common(1)[0][0] if pc else size
            if not (size - 1 <= psize <= size):
                psize = size
            # The footnote block is the run of smaller-font lines at the foot of
            # the page that starts with "n. ". Pages with no body-size text at all
            # (the arrangement of sections) are kept whole.
            cut = len(lines)
            i = len(lines) - 1
            has_body = any(sz >= psize - 0.5 for sz in sizes)
            while has_body and i >= 0 and sizes[i] < psize - 0.5:
                fm = FOOTNOTE_START.match(lines[i]["text"])
                if fm:
                    cut = i
                    # Footnotes are numbered from 1 on every page; stop there so
                    # small-type body text above (Evidence Act s.116) stays body.
                    if fm.group(1) == "1":
                        break
                i -= 1
            for ln in lines[:cut]:
                ln["text"] = _SYMBOL_STAR.sub("*", ln["text"])
                body_lines.append(MARKER.sub(lambda m: f"⟦{pno}.{m.group(1)}⟧", ln["text"]))
            cur = None
            for ln in lines[cut:]:
                m = FOOTNOTE_START.match(ln["text"])
                if m:
                    cur = f"{pno}.{m.group(1)}"
                    footnotes[cur] = ln["text"][m.end(1) + 1:].strip()
                elif cur:
                    footnotes[cur] += " " + ln["text"].strip()
        return PdfText(body="\n".join(body_lines), footnotes=resolve_ibid(split_glued(footnotes)),
                       pages=len(pdf.pages), body_size=size)


_GLUED = re.compile(r"\s(\d{1,2})\s+(?=(?:Subs|Ins|Omitted|Added|The words|Rep)\b)")


def split_glued(footnotes: dict[str, str]) -> dict[str, str]:
    """Split "…(w.e.f. 21-4-2018). 4 Subs. by s. 19, ibid." into footnotes 3 and 4
    when the typesetter dropped the full stop after a footnote number."""
    out: dict[str, str] = {}
    for key, note in footnotes.items():
        page = key.split(".")[0]
        parts = _GLUED.split(note)
        out[key] = parts[0].strip()
        for num, text in zip(parts[1::2], parts[2::2]):
            out.setdefault(f"{page}.{num}", text.strip())
    return out


def resolve_ibid(footnotes: dict[str, str]) -> dict[str, str]:
    """Footnotes often say "Subs. by s. 3, ibid." for the Act named in the
    footnote before; append that Act in brackets so each note stands alone."""
    out, last = {}, None
    for key, note in footnotes.items():  # insertion order = page order
        act = AMENDING_ACT.search(note)
        if act:
            last = act.group(0)
        elif last and re.search(r"\bibid\b", note, re.I):
            note = f"{note} [ibid. = {last}]"
        out[key] = note
    return out


def parse_footnote(marker: str, note: str) -> Amendment:
    note = re.sub(r"\s+", " ", note).strip()
    wef = None
    m = WEF.search(note)
    if m:
        d, mo, y = (int(x) for x in m.groups())
        try:
            wef = date(y, mo, d)
        except ValueError:
            wef = None
    act = AMENDING_ACT.search(note)
    kind = ACTION.match(note)
    return Amendment(
        marker=marker, note=note,
        amending_act=f"Act {act.group(1) or act.group(3)} of {act.group(2) or act.group(4)}" if act else None,
        wef=wef, kind=kind.group(1).rstrip(".").lower() if kind else None,
    )


def attach_footnotes(text: str, footnotes: dict[str, str]) -> SectionAmendments:
    """Strip markers from one section's text and return its amendments."""
    seen: list[str] = []
    for m in MARKER_TOKEN.finditer(text):
        key = f"{m.group(1)}.{m.group(2)}"
        if key not in seen:
            seen.append(key)
    clean = MARKER_TOKEN.sub("", text)
    return SectionAmendments(
        text=clean,
        amendments=[parse_footnote(k, footnotes[k]) for k in seen if k in footnotes],
    )


def strip_markers(text: str) -> str:
    return MARKER_TOKEN.sub("", text)


_MARKED_HEADING = re.compile(r"(?m)^([ \t]*)(?:\*+)?(⟦\d+\.\d+⟧)\*?\[(\d{1,3}[A-Z]{0,2})(\.?)([ \t])")
_DASH_AFTER_NUMBER = re.compile(r"(?m)^([ \t]*\d{1,3}[A-Z]{0,2})\.[—–](?=[A-Z“\"])")
_NO_SPACE_AFTER_NUMBER = re.compile(r"(?m)^([ \t]*(?:⟦\d+\.\d+⟧)?\[?\d{1,3}[A-Z]{0,2})\.(?=[A-Z“\"\[⟦])")
_TOC_LINE = re.compile(r"(?m)^[ \t]*(?:⟦\d+\.\d+⟧)?\[?(\d{1,3}[A-Z]{0,2})\.[ \t]")


def normalise_body(body: str) -> str:
    """Make inserted sections look like ordinary headings.

    An inserted section starts with its footnote marker and a bracket,
    ``⟦16.1⟧[17 “Government”.—``; move the marker after the number and add the
    full stop the typesetter sometimes dropped, giving ``17. ⟦16.1⟧[“Government”.—``.
    Also repairs a stray dash after the number (BNS ``255.—Public servant ...``)
    and a missing space (POCSO ``41.Provisions of ...``).
    """
    # Only where the previous line ended a sentence: "under section\n467.—"
    # is the tail of a wrapped heading, not a typo.
    def _dash(m: re.Match[str]) -> str:
        prev = body[max(0, m.start() - 200):m.start()].rstrip()
        return m.group(0) if prev[-1:].isalnum() else m.group(1) + ". "

    body = _DASH_AFTER_NUMBER.sub(_dash, body)
    body = _NO_SPACE_AFTER_NUMBER.sub(r"\1. ", body)
    return _MARKED_HEADING.sub(lambda m: f"{m.group(1)}{m.group(3)}.{m.group(5)}{m.group(2)}[", body)


def toc_numbers(body: str, first_section_start: int) -> list[str]:
    """Section numbers listed in the arrangement of sections, used as the
    expected list when checking a parse."""
    return [m.group(1) for m in _TOC_LINE.finditer(body[:first_section_start])]


_TOC_ENTRY = re.compile(r"(?m)^[ \t]*(?:⟦\d+\.\d+⟧)?\[?(\d{1,3}[A-Z]{0,2})\.[ \t]+([^\n]{3,200})$")


def toc_titles(body: str, first_section_start: int) -> dict[str, str]:
    return {m.group(1): m.group(2).strip().rstrip(".") for m in _TOC_ENTRY.finditer(body[:first_section_start])}


def repair_missing_headings(body: str, start: int, missing: list[str], titles: dict[str, str]) -> tuple[str, list[str]]:
    """Rewrite headings the parser missed into the standard ``n. Title.—`` form.

    Looks after ``start`` for a line that opens with the section number (a
    stray footnote digit may be glued on, as in the Evidence Act's
    ``1145. Cross-examination ...``) followed by the title listed in the
    arrangement of sections, and puts the dash after the title. Returns the
    new body and the numbers it repaired; a number whose heading cannot be
    found is left for the parse report.
    """
    fixed = []
    for n in missing:
        title = titles.get(n)
        if not title:
            continue
        title = re.split(r"[—–]", title)[0].strip().rstrip(".]")
        words = title.split()
        head = r"\s+".join(re.escape(w) for w in words)
        rx = re.compile(r"(?m)^[ \t]*\d?" + re.escape(n) + r"\.[ \t]*\[?" + head + r"\.?\]?\.?[ \t]*(?:[—–-]{1,2})?[ \t]*")
        hits = [m for m in rx.finditer(body) if m.start() >= start]
        if not hits:
            continue
        m = hits[-1]
        body = body[:m.start()] + f"{n}. {title}.—" + body[m.end():]
        fixed.append(n)
    return body, fixed
