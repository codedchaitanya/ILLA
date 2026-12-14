"""Point-in-time statute models.

A section of an Act is stored as a series of versions, each valid over a date
range. Judicial events (a provision struck down, read down or kept in abeyance)
are stored separately because they change whether a provision can be applied
without changing its text.
"""
from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, model_validator

from illa.provenance import Provenance


class Act(BaseModel):
    id: str  # short id used everywhere, e.g. "IPC", "BNS", "CrPC", "BNSS", "NI"
    name: str
    year: int
    commenced: date | None = None
    repealed: date | None = None
    repealed_by: str | None = None
    aliases: list[str] = []

    def in_force(self, on: date) -> bool:
        if self.commenced and on < self.commenced:
            return False
        if self.repealed and on >= self.repealed:
            return False
        return True


class SectionVersion(BaseModel):
    act: str
    section: str
    title: str = ""
    text: str = ""
    valid_from: date
    valid_to: date | None = None  # exclusive; None = still in force
    amended_by: str | None = None
    source: Provenance | None = None

    @model_validator(mode="after")
    def _range(self) -> "SectionVersion":
        if self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError(f"{self.act} s.{self.section}: valid_to must be after valid_from")
        return self

    def covers(self, on: date) -> bool:
        return self.valid_from <= on and (self.valid_to is None or on < self.valid_to)


class JudicialEffect(str, Enum):
    STRUCK_DOWN = "struck_down"
    READ_DOWN = "read_down"
    IN_ABEYANCE = "in_abeyance"
    UPHELD = "upheld"


class JudicialEvent(BaseModel):
    act: str
    section: str
    effect: JudicialEffect
    case: str
    citation: str
    decided_on: date
    note: str = ""
    until: date | None = None  # for interim orders such as abeyance


class ResolvedSection(BaseModel):
    """What the store returns: the version in force plus any judicial events."""

    version: SectionVersion
    events: list[JudicialEvent] = []
    applied_on: date

    @property
    def label(self) -> str:
        return f"{self.version.act} s.{self.version.section} (as in force on {self.applied_on.isoformat()})"

    @property
    def enforceable(self) -> bool:
        return not any(e.effect in (JudicialEffect.STRUCK_DOWN, JudicialEffect.IN_ABEYANCE) for e in self.events)
