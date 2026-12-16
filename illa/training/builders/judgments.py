"""Training examples from judgments (litigation and argument adapters).

All targets are text a court or the official reporter actually wrote:

* summarise        body -> the editorial headnote of the official report
* court_reasoning  facts + both sides' submissions -> the court's analysis
* argue            facts + side -> that side's recorded submissions
* rebut            facts + the other side's submissions -> this side's submissions

Nothing here is a raw "continue the text" target, and nothing is generated.
"""
from __future__ import annotations

import re

from illa.evals.builders.arguments import split_judgment
from illa.sources.cleaning import split_scr
from illa.training.prompts import SYSTEM_FOR_TASK
from illa.training.schema import ChatExample, Message

SIDE_LABEL = {"a": "the appellant / petitioner", "b": "the respondent / State"}


def _clip(text: str, limit: int) -> str:
    """Cut at a paragraph boundary so an example never ends mid-sentence."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", 0, limit)
    if cut < limit // 2:
        cut = text.rfind(". ", 0, limit) + 1
    return text[: cut if cut > 0 else limit].rstrip()


_HEADNOTE_END = re.compile(
    r"(?m)^\s*(?:Case Law Cited|List of (?:Acts|Citations|Keywords)|OTHER CASE DETAILS|Appearances\s*:|"
    r"(?:CIVIL|CRIMINAL|ORIGINAL|INHERENT|EXTRAORDINARY)[A-Z /]* JURISDICTION)")


def headnote_summary(headnote: str) -> str:
    """The 'Held' part of a headnote: drop the citation lists and appearances that follow it."""
    m = _HEADNOTE_END.search(headnote)
    return (headnote[: m.start()] if m else headnote).strip()


def _ex(rec: dict, task: str, suffix: str, user: str, answer: str) -> ChatExample:
    prov = rec.get("provenance") or {}
    return ChatExample(
        id=f"{rec['id']}:{suffix}",
        task=task,
        group=rec["id"],
        practice_area=rec.get("practice_area"),
        source=prov.get("source", ""),
        license=prov.get("license", ""),
        messages=[
            Message(role="system", content=SYSTEM_FOR_TASK[task]),
            Message(role="user", content=user),
            Message(role="assistant", content=answer),
        ],
    )


def _header(rec: dict) -> str:
    bits = [rec.get("title"), rec.get("court"), rec.get("decision_date")]
    return " | ".join(str(b) for b in bits if b)


def build_examples(rec: dict, max_input_chars: int = 24000, max_output_chars: int = 8000,
                   min_headnote_chars: int = 400) -> list[ChatExample]:
    text = rec.get("text") or "\n\n".join(rec.get("pages") or [])
    if rec.get("needs_ocr") or len(text) < 2000:
        return []
    out: list[ChatExample] = []
    head = _header(rec)
    scr = split_scr(text)

    summary = headnote_summary(scr.headnote)
    if scr.has_headnote and len(summary) >= min_headnote_chars and len(scr.body) <= max_input_chars:
        out.append(_ex(rec, "summarise", "sum",
                       f"Summarise this judgment for a lawyer: the issue, what was held, and why.\n\n{head}\n\n{scr.body}",
                       _clip(summary, max_output_chars)))

    sp = split_judgment(text)
    if sp is None:
        return out
    facts = _clip(sp.facts, max_input_chars // 2)
    side = {"a": _clip(sp.side_a, max_output_chars), "b": _clip(sp.side_b, max_output_chars)}
    half = max_input_chars // 4
    out.append(_ex(rec, "court_reasoning", "court",
                   f"{head}\n\nFacts:\n{facts}\n\nSubmissions for {SIDE_LABEL['a']}:\n{_clip(side['a'], half)}\n\n"
                   f"Submissions for {SIDE_LABEL['b']}:\n{_clip(side['b'], half)}\n\n"
                   "How should the court decide, and on what reasoning?",
                   _clip(sp.analysis, max_output_chars)))
    for me, other in (("a", "b"), ("b", "a")):
        out.append(_ex(rec, "argue", f"argue_{me}",
                       f"{head}\n\nFacts:\n{facts}\n\nDraft the submissions for {SIDE_LABEL[me]}.", side[me]))
        out.append(_ex(rec, "rebut", f"rebut_{me}",
                       f"{head}\n\nFacts:\n{facts}\n\nThe other side ({SIDE_LABEL[other]}) submits:\n"
                       f"{_clip(side[other], half)}\n\nDraft the reply for {SIDE_LABEL[me]}.", side[me]))
    return out
