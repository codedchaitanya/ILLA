"""Build ILLA-Bench argument items from judgment text.

Indian judgments usually record each side's submissions ("Learned counsel for
the appellant submitted that ...") before the court's own analysis ("We have
heard ...", "Analysis", "Discussion"). This builder splits a judgment into
facts, the two sides' submissions and the court's analysis, using those cues.

Items that cannot be split cleanly are skipped rather than guessed. Every kept
item still needs a human check before it enters the frozen benchmark.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from illa.evals.schema import ArgumentItem
from illa.provenance import Provenance

SIDE_A = r"(?:appellants?|petitioners?|applicants?|accused|revisionists?)"
SIDE_B = r"(?:respondents?|state|prosecution|complainants?|public prosecutor|app|addl\.? public prosecutor)"
_COUNSEL = r"(?:learned\s+)?(?:senior\s+)?(?:counsel|advocate|amicus|a\.?p\.?p\.?|public prosecutor|addl\.?\s+public prosecutor|standing counsel)"
SUBMISSION_A = re.compile(
    rf"(?im)^.{{0,80}}?{_COUNSEL}[^.\n]{{0,60}}?(?:for|appearing (?:for|on behalf of))\s+the\s+{SIDE_A}\b[^.\n]{{0,80}}?(?:submit|contend|argue|urge)"
)
SUBMISSION_B = re.compile(
    rf"(?im)^.{{0,80}}?(?:{_COUNSEL}[^.\n]{{0,60}}?(?:for|appearing (?:for|on behalf of))\s+the\s+{SIDE_B}\b|learned\s+(?:addl\.?\s+)?public prosecutor)[^.\n]{{0,80}}?(?:submit|contend|argue|urge|oppose|support)"
)
ANALYSIS = re.compile(
    r"(?im)^\s*(?:\d+\.\s*)?(?:we have (?:heard|considered|given)|i have (?:heard|considered|given)|"
    r"having heard|analysis|discussion|consideration|reasons?(?: and conclusion)?|findings?)\b"
)
FACTS_HINT = re.compile(r"(?im)^\s*(?:\d+\.\s*)?(?:brief\s+)?facts\b")


@dataclass
class Split:
    facts: str
    side_a: str
    side_b: str
    analysis: str


def split_judgment(text: str, min_chars: int = 200) -> Split | None:
    a = SUBMISSION_A.search(text)
    b = SUBMISSION_B.search(text)
    if not a or not b:
        return None
    first, second = (a, b) if a.start() < b.start() else (b, a)
    an = ANALYSIS.search(text, second.end())
    if not an:
        return None
    facts_start = FACTS_HINT.search(text, 0, first.start())
    facts = text[facts_start.start() if facts_start else 0:first.start()].strip()
    first_txt = text[first.start():second.start()].strip()
    second_txt = text[second.start():an.start()].strip()
    analysis = text[an.start():].strip()
    side_a, side_b = (first_txt, second_txt) if first is a else (second_txt, first_txt)
    if min(len(facts), len(side_a), len(side_b), len(analysis)) < min_chars:
        return None
    return Split(facts=facts, side_a=side_a, side_b=side_b, analysis=analysis)


def build_items(record: dict, max_chars: int = 12000) -> list[ArgumentItem]:
    """Two items per usable judgment: one per side. ``record`` is a judgment JSONL row."""
    text = record.get("text") or "\n\n".join(record.get("pages") or [])
    sp = split_judgment(text)
    if sp is None:
        return []
    criminal = bool(re.search(r"\b(?:IPC|BNS|Cr\.?P\.?C|BNSS|prosecution|accused)\b", text))
    side_a_name = "defence" if criminal and re.search(r"(?i)\baccused\b", sp.side_a[:300]) else "appellant"
    side_b_name = "prosecution" if criminal else "respondent"
    prov = record.get("provenance")
    prov = Provenance(**prov) if isinstance(prov, dict) else prov
    common = dict(
        case_title=record.get("title") or "",
        court=record.get("court") or "",
        decision_date=record.get("decision_date"),
        facts=sp.facts[:max_chars],
        court_analysis=sp.analysis[:max_chars],
        practice_area=record.get("practice_area"),
        provenance=prov,
    )
    rid = record.get("id", "x")
    return [
        ArgumentItem(id=f"{rid}:a", side=side_a_name, reference_arguments=sp.side_a[:max_chars],
                     opposing_arguments=sp.side_b[:max_chars], **common),
        ArgumentItem(id=f"{rid}:b", side=side_b_name, reference_arguments=sp.side_b[:max_chars],
                     opposing_arguments=sp.side_a[:max_chars], **common),
    ]
