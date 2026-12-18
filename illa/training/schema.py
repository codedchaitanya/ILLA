"""Chat-format training examples.

Every example is a list of chat messages, so the tokenizer's own chat template
is applied at training time and the loss is computed on assistant turns only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, model_validator

Task = Literal[
    "summarise",        # judgment body -> headnote-style summary
    "court_reasoning",  # facts + both sides -> how the court decided
    "statute_qa",       # what a provision says, on a date
    "code_mapping",     # old code <-> new code
    "argue",            # facts + side -> arguments for that side
    "rebut",            # facts + opponent's arguments -> rebuttal
    "hearing_update",   # order sheet -> structured update (JSON)
    "exam_mcq",         # exam question -> reasoning + answer
]

# Which adapter each task trains.
ADAPTER_FOR_TASK: dict[str, str] = {
    "summarise": "litigation",
    "court_reasoning": "litigation",
    "statute_qa": "litigation",
    "code_mapping": "litigation",
    "exam_mcq": "litigation",
    "argue": "arguments",
    "rebut": "arguments",
    "hearing_update": "hearing",
}


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatExample(BaseModel):
    id: str
    task: Task
    messages: list[Message]
    group: str = ""  # judgment / document id; a group never straddles train and validation
    practice_area: str | None = None
    source: str = ""
    license: str = ""

    @model_validator(mode="after")
    def _shape(self) -> "ChatExample":
        roles = [m.role for m in self.messages]
        if not roles or roles[-1] != "assistant" or "user" not in roles:
            raise ValueError(f"{self.id}: an example needs a user turn and must end with an assistant turn")
        if not self.messages[-1].content.strip():
            raise ValueError(f"{self.id}: empty assistant answer")
        return self

    @property
    def adapter(self) -> str:
        return ADAPTER_FOR_TASK[self.task]

    @property
    def text(self) -> str:
        return "\n".join(m.content for m in self.messages if m.role != "system")


def write_examples(examples: Iterable[ChatExample], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.model_dump_json() + "\n")
            n += 1
    return n


def read_examples(path: str | Path) -> list[ChatExample]:
    # split("\n"), not splitlines(): judgment text can hold U+2028 and other line breaks inside strings
    return [ChatExample(**json.loads(l)) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]
