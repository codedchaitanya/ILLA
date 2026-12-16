"""Official old-code to new-code correspondence tables from BPR&D (MHA).

The Bureau of Police Research and Development published, for each new
criminal code, a "Correspondence Table and Comparison Summary" listing every
new section with the old section(s) it replaces and a note on what changed:

* BNS to IPC, BNSS to CrPC, BSA to Indian Evidence Act
* https://bprd.mha.gov.in/uploads/pdf/<file>.pdf (mirror of bprd.nic.in, whose
  certificate has expired)

The PDFs are ruled tables with fixed column positions. Generic table
extraction drops rows on some pages, so this parser reads words by position:
columns from the vertical rules, rows from the horizontal rules, and a new
row wherever a new section number starts in the first column.

The section pairs are transcribed from the official table. The ``relation``
column (equivalent / modified / split / merged / new) is derived from the
table's own comparison note by simple rules, so it is a reading aid, not an
official classification; the full note is kept in ``summary``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

BASE_URL = "https://bprd.mha.gov.in/uploads/pdf/"


@dataclass(frozen=True)
class TableSpec:
    new_act: str
    old_act: str
    file: str
    columns: tuple[str, str, str, str]  # order of new/subject/old/summary on the page


TABLES = {
    "BNS": TableSpec("BNS", "IPC", "COMPARISON SUMMARY BNS to IPC .pdf", ("new", "subject", "old", "summary")),
    "BNSS": TableSpec("BNSS", "CrPC", "Comparison summary BNSS to CrPC.pdf", ("new", "subject", "old", "summary")),
    "BSA": TableSpec("BSA", "IEA", "Comparison Summary BSA to IEA.pdf", ("new", "old", "subject", "summary")),
}


def url_for(spec: TableSpec) -> str:
    return BASE_URL + spec.file.replace(" ", "%20")


@dataclass
class Row:
    page: int
    cells: dict[str, str] = field(default_factory=dict)

    def add(self, col: str, text: str) -> None:
        self.cells[col] = (self.cells.get(col, "") + " " + text).strip()


_ROW_START = re.compile(r"^(\d{1,3}[A-Z]{0,2}\b|Explanat|First|Second|Third|Proviso|Illustrat)", re.I)
_HEADER = re.compile(r"^(BNS|BNSS|BSA|IPC|CrPC|IEA)\b", re.I)


def read_rows(path: str | Path, spec: TableSpec) -> list[Row]:
    """Rows of the correspondence table, in page order.

    A row starts at a horizontal rule when the first column has text there,
    or, where the rule is missing, at a line whose first column starts a new
    entry after a line with nothing in the first column. A region with an
    empty first column at the top of a page continues the previous row.
    """
    import pdfplumber

    rows: list[Row] = []
    cur: Row | None = None
    first_col = spec.columns[0]
    with pdfplumber.open(str(path)) as pdf:
        xs: list[float] = []
        for pno, pg in enumerate(pdf.pages, start=1):
            rules = pg.rects + pg.lines
            vx = sorted({round(r["x0"]) for r in rules if abs(r["x0"] - r["x1"]) < 2})
            if len(vx) >= 5:
                xs = vx[:5]
            if len(xs) < 5:
                continue
            hy = sorted({round(r["top"]) for r in rules
                         if abs(r["top"] - r["bottom"]) < 2 and r["x1"] - r["x0"] > 30})
            words = [w for w in pg.extract_words(y_tolerance=2) if xs[0] - 3 <= w["x0"] < xs[4]]
            if pno == 1 and hy:
                words = [w for w in words if w["top"] >= hy[0] - 1]
            if not words:
                continue

            def col_of(w) -> str:
                for i in range(4):
                    if w["x0"] < xs[i + 1] - 2:
                        return spec.columns[i]
                return spec.columns[3]

            lines: dict[int, list[dict]] = {}
            for w in sorted(words, key=lambda w: w["top"]):
                key = next((k for k in lines if abs(k - w["top"]) <= 2), None)
                lines.setdefault(key if key is not None else round(w["top"]), []).append(w)
            prev_region, prev_had_fc = None, False
            for top in sorted(lines):
                lw = sorted(lines[top], key=lambda w: w["x0"])
                region = sum(1 for y in hy if y <= top + 1)
                fc = " ".join(w["text"] for w in lw if col_of(w) == first_col)
                if region != prev_region:
                    start_new = bool(fc)
                else:
                    start_new = bool(fc) and bool(_ROW_START.match(fc)) and not prev_had_fc
                if start_new or cur is None:
                    cur = Row(page=pno)
                    rows.append(cur)
                for w in lw:
                    cur.add(col_of(w), w["text"])
                prev_region, prev_had_fc = region, bool(fc)
    return [r for r in rows if not _is_header(r)]


def _is_header(r: Row) -> bool:
    txt = " ".join(r.cells.values())
    return bool(_HEADER.match(r.cells.get("new", ""))) or "CORRESPONDENCE TABLE" in txt or txt.startswith("©")


# ---------------------------------------------------------------- normalising

_SEC = re.compile(r"\d{1,3}[A-Z]{0,2}(?:\s*\(\s*[0-9a-z]{1,4}\s*\))*", re.I)
_NEW_WORD = re.compile(r"^\s*(new|newly|-|–|—)?\s*$", re.I)


def norm_section(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("()", "")


def split_new(cell: str) -> list[str]:
    """'351 (2)/ (3)' -> ['351(2)', '351(3)']; '309 (1), (2), (3)' -> three rows."""
    cell = cell.strip()
    m = re.match(r"^(\d{1,3}[A-Z]{0,2})\s*((?:\(\s*[0-9a-z]{1,4}\s*\)\s*(?:[/,&]|and)?\s*)+)$", cell, re.I)
    if m:
        subs = re.findall(r"\(\s*([0-9a-z]{1,4})\s*\)", m.group(2))
        # "2(1)(a)" is one nested clause, "351 (2)/ (3)" is two subsections.
        if re.search(r"\)\s*(?:[/,&]|and)\s*\(", m.group(2)):
            return [f"{m.group(1)}({s})" for s in subs]
    return [norm_section(cell)] if cell else []


def split_old(cell: str) -> list[str]:
    """Old-section cell to a list of section ids. Ranges ('230 to 232') are
    expanded only for plain numbers."""
    cell = re.sub(r"(?i)\b(IPC|CrPC|IEA)\b", "", cell)
    cell = re.sub(r"(?i)\b(Interpret\s*ation\s*clause|Explanat\s*ion|Clause-\d|para\s*\d+|sub-?\s*section)\b", " ", cell)
    if _NEW_WORD.match(cell) or cell.strip().lower().startswith("new"):
        return []
    out: list[str] = []
    for part in re.split(r"\s*(?:,|&|/|\band\b|;)\s*", cell):
        part = part.strip().rstrip(".,")
        if not part:
            continue
        rng = re.match(r"^(\d{1,3})\s*to\s*(\d{1,3})$", part)
        if rng:
            a, b = int(rng.group(1)), int(rng.group(2))
            if 0 < b - a < 40:
                out += [str(i) for i in range(a, b + 1)]
                continue
        m = _SEC.match(part)
        if m:
            out.append(norm_section(m.group(0)))
    return out


# Sentences that only say the text moved (renumbered, folded into a
# sub-section, heading dropped, "Code" now "Sanhita") without changing it.
_NEUTRAL = re.compile(
    r"^(no (other )?changes?|no substantial change|same|unchanged|ditto"
    r"|(the )?(ipc|crpc|iea)? ?section is (included|incorporated|reproduced) as (a )?sub-? ?section"
    r"( in (the )?(bns|bnss|bsa))?( sans (the )?heading)?"
    r"|no change,? except .{0,30}section is (included|incorporated) as (a )?sub-? ?section.{0,40}"
    r"|sans heading|(the )?heading (is )?(dropped|omitted|removed)"
    r"|.{0,40}\b(code|act)\b.{0,12}\b(is )?replaced (with|by) .{0,12}\b(sanhita|adhiniyam)\b.{0,200})$",
    re.I,
)


def classify(summary: str, n_old: int, prev: str | None) -> str:
    """equivalent / modified / merged / new, from the table's comparison note.

    "Ditto." repeats the previous row's note, so it takes that row's class.
    """
    s = summary.strip()
    if n_old == 0:
        return "new"
    if re.match(r"(?i)^ditto\.?$", s) and prev:
        return prev if prev != "new" else "equivalent"
    if n_old > 1:
        return "merged"
    sentences = [x.strip() for x in re.split(r"(?<=[.;])\s+", s) if x.strip()]
    if not sentences or all(_NEUTRAL.match(x.rstrip(".;")) for x in sentences):
        return "equivalent"
    return "modified"


# ------------------------------------------------------------------ building

_FOOTER = re.compile(r"©\s*Anil|Kishore\s+Yadav,?\s+IPS,?\s+Director,?\s+CAPT\s+Bhopal|©")
CSV_FIELDS = ["old_act", "old_section", "new_act", "new_section", "relation", "note",
              "verified", "source", "subject", "summary", "page"]


def _clean(s: str) -> str:
    s = _FOOTER.sub(" ", s)
    s = re.sub(r"(\w)- (\w)", r"\1-\2", s)  # "non- cognizable" from line wraps
    return re.sub(r"\s+", " ", s).strip()


def mapping_rows(rows: list[Row], spec: TableSpec, source_url: str) -> tuple[list[dict], list[dict]]:
    """CSV rows (one per old/new pair) and the table rows that could not be read."""
    out, skipped = [], []
    prev_rel: str | None = None
    seen_first = False
    for r in rows:
        new_cell = _clean(r.cells.get("new", ""))
        if not seen_first and not re.match(r"^\d", new_cell):
            continue  # title lines above the table
        seen_first = True
        old_cell = _clean(r.cells.get("old", ""))
        subject = _clean(r.cells.get("subject", ""))
        summary = _clean(r.cells.get("summary", ""))
        news = split_new(new_cell) if re.match(r"^\d", new_cell) else []
        if not news:
            # Provisos and explanations listed as their own rows ("First proviso
            # to section 22") keep the cell text as the new provision.
            if new_cell:
                news = [new_cell]
            else:
                skipped.append({"page": r.page, "cells": r.cells})
                continue
        olds = split_old(old_cell)
        rel = classify(summary, len(olds), prev_rel)
        prev_rel = rel
        for n in news:
            base = dict(new_act=spec.new_act, new_section=n, relation=rel, note=summary,
                        verified="true", source=source_url, subject=subject, summary=summary, page=r.page)
            if olds:
                for o in olds:
                    out.append(dict(old_act=spec.old_act, old_section=o, **base))
            else:
                out.append(dict(old_act=spec.old_act, old_section="", **base))
    # An old section spread over several new ones is a split.
    by_old: dict[str, set[str]] = {}
    for row in out:
        if row["old_section"]:
            by_old.setdefault(row["old_section"], set()).add(re.match(r"\d+[A-Z]*", row["new_section"]).group(0)
                                                             if re.match(r"\d", row["new_section"]) else row["new_section"])
    for row in out:
        if row["old_section"] and len(by_old[row["old_section"]]) > 1 and row["relation"] in ("equivalent", "modified"):
            row["relation"] = "split"
    return out, skipped
