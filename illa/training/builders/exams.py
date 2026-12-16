"""Exam MCQ examples (CLAT, judicial services).

Used only when the item carries a written explanation, so the model learns the
reasoning and not just a letter. Questions on the old criminal codes get the
new-code reference appended when a verified mapping exists.
"""
from __future__ import annotations

from illa.citations.parser import parse_statutes
from illa.law.correspondence import CorrespondenceTable
from illa.training.prompts import SYSTEM_FOR_TASK
from illa.training.schema import ChatExample, Message


def exam_example(eid: str, question: str, options: dict[str, str], answer: str, explanation: str,
                 table: CorrespondenceTable | None = None, source: str = "manual") -> ChatExample | None:
    if not explanation or len(explanation.strip()) < 40 or answer not in options:
        return None
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    note = ""
    if table is not None:
        seen = []
        for c in parse_statutes(f"{question} {explanation}"):
            for m in table.to_new(c.act, c.section.split("(")[0]):
                if m.verified and m.display() not in seen:
                    seen.append(m.display())
        if seen:
            note = "\n\nUnder the new codes: " + "; ".join(seen) + "."
    body = f"{explanation.strip()}{note}\n\nAnswer: {answer}. {options[answer]}"
    return ChatExample(id=eid, task="exam_mcq", group=eid, source=source,
                       messages=[Message(role="system", content=SYSTEM_FOR_TASK["exam_mcq"]),
                                 Message(role="user", content=f"{question.strip()}\n{opts}\n\nExplain, then give the answer."),
                                 Message(role="assistant", content=body)])
