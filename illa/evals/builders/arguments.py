"""Build ILLA-Bench argument items from judgment text.

Judgments record each side's submissions ("Learned senior counsel for the
appellant submitted ...") before the court's own analysis. This builder labels
each paragraph of the judgment body as facts, side A submissions, side B
submissions or analysis, and emits one item per side.

Side A is whoever moved the court (appellant, petitioner, applicant, accused in
a criminal appeal). Side B is whoever answers (respondent, State, Union,
revenue, complainant). A submission paragraph that does not name a side inherits
the side of the paragraph before it.

Judgments that cannot be split cleanly are skipped rather than guessed. Every
kept item still needs a human check before it enters the frozen benchmark.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from illa.evals.schema import ArgumentItem
from illa.provenance import Provenance
from illa.sources.cleaning import paragraphs, split_scr

_COUNSEL = (r"(?:counsel|advocate|amicus(?: curiae)?|solicitor general|attorney general|advocate general|"
            r"\bA\.?S\.?G\b|\bA\.?A\.?G\b|public prosecutor|\bA\.?P\.?P\b|standing counsel)")
_VERB = (r"(?:submit\w*|contend\w*|argu\w+|urg\w+|canvass\w*|assail\w*|pointed out|relied|reli(?:es|ance)|"
         r"would (?:submit|contend|urge)|made the following submissions|sought to|emphasi[sz]\w+|"
         r"highlighted|maintained|prayed|conceded|supported|opposed|defend\w*)")
SUBMISSION = re.compile(rf"(?is)\blearned\b.{{0,80}}?{_COUNSEL}.{{0,400}}?\b{_VERB}|"
                        rf"\b(?:submissions?|contentions?|arguments?)\s+(?:on behalf )?of\s+(?:the\s+)?"
                        rf"(?:appellants?|petitioners?|respondents?|state|revenue)")
_LEAD = rf"(?is){_COUNSEL}[^.;]{{0,90}}?\b(?:for|on behalf of|representing)\s+(?:the\s+)?(?:\w+[- ])?"
SIDE_A = re.compile(_LEAD +
                    r"(?:appellants?|petitioners?|applicants?|accused|revisionists?|assessees?|claimants?)\b")
SIDE_B = re.compile(_LEAD +
                    r"(?:respondents?|state|union(?: of india)?|revenue|prosecution|complainants?|department|"
                    r"caveators?|contesting respondents?)\b|(?i:public prosecutor|solicitor general|"
                    r"attorney general|advocate general|\bA\.?S\.?G\b|\bA\.?A\.?G\b)")
ANALYSIS_START = re.compile(
    r"(?i)^\s*(?:\d+\.\s*)?(?:we have|i have|having) (?:heard|considered|given|perused|carefully)|"
    r"^\s*(?:\d+\.\s*)?(?:analysis|discussion|consideration|our view|findings?|reasons?)\b|"
    r"\b(?:we have (?:heard|considered|given (?:our )?(?:anxious|thoughtful|careful))|"
    r"having heard (?:the )?learned|rival (?:submissions|contentions)|"
    r"(?:question|issue|point)s? (?:that )?(?:arises?|falls?) for (?:our )?(?:consideration|determination))")


@dataclass
class Split:
    facts: str
    side_a: str
    side_b: str
    analysis: str


def _side(par: str, last: str | None) -> str | None:
    head = par[:400]
    a, b = SIDE_A.search(head), SIDE_B.search(head)
    if a and b:
        return "a" if a.start() < b.start() else "b"
    if a:
        return "a"
    if b:
        return "b"
    return last


def label_paragraphs(pars: list[str]) -> list[str]:
    """One label per paragraph: 'facts', 'a', 'b' or 'analysis'."""
    labels: list[str] = []
    last_side: str | None = None
    seen_sub = False
    in_analysis = False
    sub_idx = [i for i, p in enumerate(pars) if SUBMISSION.search(p[:600])]
    last_sub = sub_idx[-1] if sub_idx else -1
    for i, p in enumerate(pars):
        if in_analysis:
            labels.append("analysis")
            continue
        is_sub = i in sub_idx
        if seen_sub and not is_sub and (ANALYSIS_START.search(p[:300]) or i > last_sub):
            in_analysis = True
            labels.append("analysis")
            continue
        if is_sub:
            side = _side(p, last_side)
            if side is None:
                labels.append("facts")
                continue
            seen_sub, last_side = True, side
            labels.append(side)
        elif seen_sub and last_side and i < last_sub and len(p) < 2500 and not ANALYSIS_START.search(p[:300]):
            # continuation of a multi-paragraph submission (lettered points etc.)
            labels.append(last_side)
        else:
            labels.append("facts" if not seen_sub else "analysis")
            in_analysis = seen_sub
    return labels


def split_judgment(text: str, min_chars: int = 200) -> Split | None:
    body = split_scr(text).body
    pars = paragraphs(body)
    labels = label_paragraphs(pars)
    parts = {k: "\n\n".join(p for p, l in zip(pars, labels) if l == k) for k in ("facts", "a", "b", "analysis")}
    if min(len(v) for v in parts.values()) < min_chars:
        return None
    return Split(facts=parts["facts"], side_a=parts["a"], side_b=parts["b"], analysis=parts["analysis"])


def build_items(record: dict, max_chars: int = 12000) -> list[ArgumentItem]:
    """Two items per usable judgment: one per side. ``record`` is a judgment JSONL row."""
    text = record.get("text") or "\n\n".join(record.get("pages") or [])
    sp = split_judgment(text)
    if sp is None:
        return []
    criminal = bool(re.search(r"\b(?:IPC|BNS|Cr\.?P\.?C|BNSS|prosecution|accused|FIR)\b", text))
    side_a_name = "defence" if criminal and re.search(r"(?i)\b(?:accused|convict)", sp.side_a[:600]) else "appellant"
    side_b_name = "prosecution" if side_a_name == "defence" else "respondent"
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
