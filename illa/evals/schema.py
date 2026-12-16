"""Shared record types for the evaluation harness."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from illa.provenance import Provenance


class MCQItem(BaseModel):
    id: str
    question: str
    options: dict[str, str]  # {"A": "...", "B": "..."}
    answer: str              # letter
    language: str = "English"
    domain: str = "unknown"
    question_type: str = "MCQ"
    source: str = ""


class MCQResult(BaseModel):
    id: str
    predicted: str | None
    answer: str
    correct: bool
    language: str
    domain: str
    question_type: str = "MCQ"
    raw_output: str = ""


class ArgumentItem(BaseModel):
    """One ILLA-Bench argument item built from a judgment.

    The model sees the facts and must draft one side's arguments. References are
    what counsel actually submitted and what the court held.
    """

    id: str
    case_title: str
    court: str
    decision_date: str | None = None
    facts: str
    side: Literal["petitioner", "respondent", "prosecution", "defence", "appellant"]
    reference_arguments: str
    opposing_arguments: str = ""
    court_analysis: str = ""
    statutes: list[str] = []
    practice_area: str | None = None
    provenance: Provenance | None = None


class HearingItem(BaseModel):
    """An order sheet with gold fields for hearing-update extraction."""

    id: str
    text: str
    gold: dict[str, str | list[str] | None]
