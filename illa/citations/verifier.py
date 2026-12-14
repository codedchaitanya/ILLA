"""Citation verification for generated text (layers 1-4 of the plan).

1. Grounding: every claim that cites must use ``[cite:ID]`` markers that point
   at passages actually retrieved for this answer.
2. Statutes: each statute citation must resolve in the point-in-time store for
   the date that applies to the matter, and must be enforceable on that date.
3. Cases: each case citation must resolve in the case index.
4. Support: the cited passage must support the sentence (pluggable checker,
   e.g. an NLI / AlignScore model). Skipped when no checker is given.

Layer 5 (a citator: is the case still good law?) comes later.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Callable, Mapping, Protocol

from illa.citations.parser import CaseCitation, StatuteCitation, parse_cases, parse_statutes
from illa.law.date_rules import statute_date_for
from illa.law.store import SectionNotFound, StatuteStore

CITE_MARK = re.compile(r"\[cite:(?P<id>[A-Za-z0-9_.:\-]+)\]")


class Status(str, Enum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"      # could not be resolved (not in store or index)
    UNSUPPORTED = "unsupported"    # resolved, but the passage does not support it
    NOT_ENFORCEABLE = "not_enforceable"  # struck down / in abeyance on that date
    UNGROUNDED = "ungrounded"      # [cite:ID] that was not retrieved


class CaseIndex(Protocol):
    def lookup(self, citation: CaseCitation) -> str | None:
        """Return a case id if the citation exists, else None."""


@dataclass
class Finding:
    kind: str  # "grounding" | "statute" | "case" | "support"
    target: str
    status: Status
    detail: str = ""


@dataclass
class VerificationReport:
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(f.status == Status.VERIFIED for f in self.findings)

    def by_status(self, status: Status) -> list[Finding]:
        return [f for f in self.findings if f.status == status]

    @property
    def precision(self) -> float | None:
        if not self.findings:
            return None
        return len(self.by_status(Status.VERIFIED)) / len(self.findings)


SupportChecker = Callable[[str, str], bool]  # (sentence, passage) -> supported?


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", text) if s.strip()]


def verify(
    text: str,
    retrieved: Mapping[str, str],
    store: StatuteStore | None = None,
    offence_date: date | None = None,
    proceeding_started: date | None = None,
    case_index: CaseIndex | None = None,
    support_checker: SupportChecker | None = None,
) -> VerificationReport:
    report = VerificationReport()

    # Layer 1 + 4: grounding and support, per sentence.
    for sent in _sentences(text):
        for m in CITE_MARK.finditer(sent):
            pid = m.group("id")
            if pid not in retrieved:
                report.findings.append(Finding("grounding", pid, Status.UNGROUNDED,
                                               "cited passage was not retrieved for this answer"))
                continue
            if support_checker is None:
                report.findings.append(Finding("grounding", pid, Status.VERIFIED))
                continue
            claim = CITE_MARK.sub("", sent).strip()
            ok = support_checker(claim, retrieved[pid])
            report.findings.append(Finding("support", pid, Status.VERIFIED if ok else Status.UNSUPPORTED))

    plain = CITE_MARK.sub("", text)

    # Layer 2: statutes.
    if store is not None:
        seen: set[str] = set()
        for c in parse_statutes(plain):
            if c.key in seen:
                continue
            seen.add(c.key)
            report.findings.append(_check_statute(c, store, offence_date, proceeding_started))

    # Layer 3: cases.
    if case_index is not None:
        for c in parse_cases(plain):
            cid = case_index.lookup(c)
            report.findings.append(
                Finding("case", c.key, Status.VERIFIED if cid else Status.UNVERIFIED,
                        f"case id {cid}" if cid else "not found in case index")
            )
    return report


def _check_statute(c: StatuteCitation, store: StatuteStore, offence_date: date | None,
                   proceeding_started: date | None) -> Finding:
    base = c.section.split("(")[0]
    if offence_date is None:
        ok = store.has_section(c.act, c.section) or store.has_section(c.act, base)
        return Finding("statute", c.key, Status.VERIFIED if ok else Status.UNVERIFIED,
                       "" if ok else "section not in statute store")
    on = statute_date_for(c.act, offence_date, proceeding_started)
    for sec in (c.section, base):
        try:
            r = store.get(c.act, sec, on)
        except SectionNotFound:
            continue
        if not r.enforceable:
            ev = "; ".join(f"{e.effect.value} in {e.case}" for e in r.events)
            return Finding("statute", c.key, Status.NOT_ENFORCEABLE, ev)
        return Finding("statute", c.key, Status.VERIFIED, r.label)
    return Finding("statute", c.key, Status.UNVERIFIED, f"no version in force on {on.isoformat()}")


class DictCaseIndex:
    """Simple case index keyed by ``CaseCitation.key``; good for tests and small sets."""

    def __init__(self, entries: Mapping[str, str]):
        self.entries = dict(entries)

    def lookup(self, citation: CaseCitation) -> str | None:
        return self.entries.get(citation.key)
