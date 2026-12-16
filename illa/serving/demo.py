"""Demo mode: a rule-based stand-in for the model.

It lets the whole product be clicked through without a GPU: upload, search,
the argument flow, citation checks and the hearing log all run for real. The
"drafts" are stitched from retrieved passages and are labelled as demo output
everywhere they appear. Nothing produced here is model output, and nothing
here may be used to report quality.
"""
from __future__ import annotations

import json
import re
from typing import Iterator

from illa.serving.client import Completion, Messages
from illa.training.builders.hearings import weak_label

LABEL = "[Demo mode: placeholder text built from your case file, not model output]"
_PASSAGE = re.compile(r"(?m)^\[(?P<id>[^\]\s]+:p\d+:\d+)\](?: \(page \d+\))? (?P<text>.+)$")


def _first_sentence(text: str, limit: int = 220) -> str:
    text = re.sub(r"^\s*\d{1,3}\.\s+", "", text.strip())
    s = re.split(r"(?<=[.;])\s", text, maxsplit=1)[0]
    return (s[:limit].rsplit(" ", 1)[0] + "…") if len(s) > limit else s


class DemoLLM:
    def complete(self, messages: Messages, adapter: str = "litigation", max_tokens: int = 1024,
                 temperature: float = 0.2) -> Completion:
        user = messages[-1]["content"]
        if adapter == "hearing":
            order = user.split("Court order:", 1)[-1]
            u = weak_label(order)
            adjourned = bool(re.search(r"(?i)adjourn|list(ed)? on|put up|renotify", order))
            text = json.dumps({**u.model_dump(), "status": "adjourned" if adjourned else None})
        else:
            passages = [(m.group("id"), m.group("text")) for m in _PASSAGE.finditer(user)]
            if "Summarise" in user or "Merge these partial summaries" in user:
                body = "\n".join(f"- {_first_sentence(t)} [cite:{pid}]" for pid, t in passages[:12]) or user[-600:]
                text = f"{LABEL}\n{body}"
            else:
                side = re.search(r"(?:submissions|reply) for the (\w+)", user)
                head = f"Submissions for the {side.group(1)}" if side else "Submissions"
                points = [f"{i}. The record shows: {_first_sentence(t)} [cite:{pid}]"
                          for i, (pid, t) in enumerate(passages[:5], 1)]
                text = f"{LABEL}\n{head}\n" + ("\n".join(points) or "1. No passages were found in the case file for this issue.")
        return Completion(text=text, model=f"demo:{adapter}", total_s=0.0)

    def stream(self, messages: Messages, adapter: str = "litigation", max_tokens: int = 1024,
               temperature: float = 0.2) -> Iterator[str]:
        yield self.complete(messages, adapter, max_tokens, temperature).text
