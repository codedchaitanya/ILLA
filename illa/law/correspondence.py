"""Old-code to new-code correspondence (IPC→BNS, CrPC→BNSS, IEA→BSA).

``data/law/correspondence.csv`` is transcribed from the official BPR&D (MHA)
correspondence tables by ``scripts/fetch_correspondence.py``; its section pairs
are ``verified=true``. Its ``relation`` column is derived from the table's own
comparison note (kept in ``note``), so treat it as a reading aid. Old sections
the official table does not list are left out and reported in
``data/law/correspondence_report.json``; lookups for them say so.
``data/law/correspondence_seed.csv`` is the earlier hand-written seed, kept for
tests and comparison (every row ``verified=false``).

Citations shown to a lawyer always keep both sides, e.g. "IPC 420 (now BNS 318(4))",
and say when the new provision is changed or has no equivalent.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

LAW_DIR = Path(__file__).resolve().parents[2] / "data" / "law"
DEFAULT_SEED = LAW_DIR / "correspondence_seed.csv"
OFFICIAL_TABLE = LAW_DIR / "correspondence.csv"


class Relation(str, Enum):
    EQUIVALENT = "equivalent"        # same ingredients, renumbered
    MODIFIED = "modified"            # ingredients or punishment changed
    SPLIT = "split"                  # one old section maps to several new ones
    MERGED = "merged"
    NO_EQUIVALENT = "no_equivalent"  # omitted or no direct counterpart
    NEW = "new"                      # new provision with no old counterpart


@dataclass(frozen=True)
class Mapping:
    old_act: str
    old_section: str
    new_act: str | None
    new_section: str | None
    relation: Relation
    note: str = ""
    verified: bool = False
    source: str = ""

    def display(self) -> str:
        old = f"{self.old_act} {self.old_section}"
        if self.relation == Relation.NO_EQUIVALENT or not self.new_section:
            return f"{old} (no direct equivalent in {self.new_act or 'the new code'})"
        tag = "" if self.relation == Relation.EQUIVALENT else f", {self.relation.value}"
        return f"{old} (now {self.new_act} {self.new_section}{tag})"


NEW_CODE = {"IPC": "BNS", "CRPC": "BNSS", "IEA": "BSA"}


class CorrespondenceTable:
    def __init__(self, rows: list[Mapping]):
        self.rows = rows
        self._fwd: dict[tuple[str, str], list[Mapping]] = {}
        self._rev: dict[tuple[str, str], list[Mapping]] = {}
        for r in rows:
            if not r.old_section:  # a provision new in the new code
                continue
            self._fwd.setdefault((r.old_act.upper(), r.old_section.upper()), []).append(r)
            if r.new_act and r.new_section:
                self._rev.setdefault((r.new_act.upper(), _base(r.new_section)), []).append(r)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CorrespondenceTable":
        """The official table if it has been built, else the seed."""
        if path is None:
            path = OFFICIAL_TABLE if OFFICIAL_TABLE.exists() else DEFAULT_SEED
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            for d in csv.DictReader(f):
                rows.append(
                    Mapping(
                        old_act=d["old_act"].strip(),
                        old_section=d["old_section"].strip(),
                        new_act=d["new_act"].strip() or None,
                        new_section=d["new_section"].strip() or None,
                        relation=Relation(d["relation"].strip()),
                        note=d.get("note", "").strip(),
                        verified=d.get("verified", "false").strip().lower() == "true",
                        source=d.get("source", "").strip(),
                    )
                )
        return cls(rows)

    def to_new(self, act: str, section: str) -> list[Mapping]:
        return self._fwd.get((act.upper(), section.upper()), [])

    def to_old(self, act: str, section: str) -> list[Mapping]:
        return self._rev.get((act.upper(), _base(section)), [])

    def display(self, act: str, section: str) -> str:
        maps = self.to_new(act, section)
        if not maps:
            return f"{act} {section} (mapping not in table: check manually)"
        return "; ".join(m.display() for m in maps)

    def unverified(self) -> list[Mapping]:
        return [r for r in self.rows if not r.verified]


def _base(section: str) -> str:
    """'318(4)' -> '318' so a lookup by bare section number also matches."""
    return section.split("(")[0].strip().upper()
