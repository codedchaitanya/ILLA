"""Hearing updates: an order (pasted or uploaded) becomes a structured entry in the matter's hearing log."""
from __future__ import annotations

import json
import re

from illa.matter.store import MatterStore
from illa.serving.client import LLMClient
from illa.training.builders.hearings import HearingUpdate, weak_label
from illa.training.prompts import HEARING


def parse_update(raw: str) -> HearingUpdate | None:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return HearingUpdate(**{k: v for k, v in data.items() if k in HearingUpdate.model_fields})
    except (ValueError, TypeError):
        return None


def log_hearing(store: MatterStore, llm: LLMClient, matter_id: str, order_text: str,
                source_doc: str | None = None) -> dict:
    """Extract an update with the hearing adapter and store it.

    Dates the model gives are checked against the order text by rule; a date the
    rules find but the model contradicts is flagged for the lawyer to confirm.
    """
    raw = llm.complete([{"role": "system", "content": HEARING},
                        {"role": "user", "content": f"Court order:\n\n{order_text.strip()}"}],
                       adapter="hearing", max_tokens=600, temperature=0.0).text
    update = parse_update(raw)
    rule = weak_label(order_text)
    flags = []
    if update is None:
        update = rule
        flags.append("The model's reply could not be read; only dates found by rule were recorded.")
    else:
        for name in ("order_date", "next_date"):
            got, expect = getattr(update, name), getattr(rule, name)
            if expect and got and got != expect:
                flags.append(f"{name}: model said {got}, the order text reads {expect}. Please confirm.")
            elif expect and not got:
                setattr(update, name, expect)
    entry = store.add_hearing(matter_id, {**update.model_dump(), "needs_confirmation": flags}, source_doc)
    return entry
