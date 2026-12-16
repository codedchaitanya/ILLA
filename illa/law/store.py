"""In-memory point-in-time statute store.

``StatuteStore.get(act, section, on_date)`` returns the text in force on that
date and any judicial events that had happened by then. The store is loaded
from JSONL so the same files can later back a database table.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from illa.law.models import Act, JudicialEvent, ResolvedSection, SectionVersion


class SectionNotFound(KeyError):
    pass


class StatuteStore:
    def __init__(self) -> None:
        self.acts: dict[str, Act] = {}
        self._alias: dict[str, str] = {}
        self._versions: dict[tuple[str, str], list[SectionVersion]] = defaultdict(list)
        self._events: dict[tuple[str, str], list[JudicialEvent]] = defaultdict(list)

    # ---- loading -------------------------------------------------------
    def add_act(self, act: Act) -> None:
        self.acts[act.id] = act
        for name in [act.id, act.name, *act.aliases]:
            self._alias[_norm(name)] = act.id

    def add_version(self, v: SectionVersion | dict) -> None:
        if isinstance(v, dict):
            v = SectionVersion(**v)
        act = self.resolve_act(v.act)
        key = (act, v.section.upper())
        for other in self._versions[key]:
            if _overlaps(other, v):
                raise ValueError(f"Overlapping versions for {act} s.{v.section}")
        self._versions[key].append(v)
        self._versions[key].sort(key=lambda x: x.valid_from)

    def add_event(self, e: JudicialEvent | dict) -> None:
        if isinstance(e, dict):
            e = JudicialEvent(**e)
        self._events[(self.resolve_act(e.act), e.section.upper())].append(e)

    @classmethod
    def from_dir(cls, path: str | Path, sections: bool = True) -> "StatuteStore":
        """Load ``acts.jsonl``, ``sections.jsonl`` and ``events.jsonl`` if present.

        ``sections=False`` loads only the Acts and judicial events, for tests
        that add their own section versions.
        """
        path = Path(path)
        store = cls()
        loaders = [("acts", lambda d: store.add_act(Act(**d))),
                   ("sections", store.add_version),
                   ("events", store.add_event)]
        for name, adder in loaders:
            if name == "sections" and not sections:
                continue
            f = path / f"{name}.jsonl"
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        adder(json.loads(line))
        return store

    # ---- queries -------------------------------------------------------
    def resolve_act(self, name: str) -> str:
        return self._alias.get(_norm(name), name)

    def has_section(self, act: str, section: str) -> bool:
        return (self.resolve_act(act), section.upper()) in self._versions

    def get(self, act: str, section: str, on_date: date) -> ResolvedSection:
        act_id = self.resolve_act(act)
        key = (act_id, section.upper())
        versions = self._versions.get(key)
        if not versions:
            raise SectionNotFound(f"{act_id} s.{section} is not in the store")
        for v in versions:
            if v.covers(on_date):
                events = [e for e in self._events.get(key, []) if e.decided_on <= on_date
                          and (e.until is None or on_date < e.until)]
                return ResolvedSection(version=v, events=events, applied_on=on_date)
        raise SectionNotFound(
            f"{act_id} s.{section} had no version in force on {on_date.isoformat()}"
        )

    def history(self, act: str, section: str) -> list[SectionVersion]:
        return list(self._versions.get((self.resolve_act(act), section.upper()), []))


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _overlaps(a: SectionVersion, b: SectionVersion) -> bool:
    a_end = a.valid_to or date.max
    b_end = b.valid_to or date.max
    return a.valid_from < b_end and b.valid_from < a_end
