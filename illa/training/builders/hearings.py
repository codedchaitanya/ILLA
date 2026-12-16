"""Hearing-update examples: a court order in, a structured update out.

``HearingUpdate`` is the product's output schema. Gold labels come from
advocates. Until those exist, ``weak_label`` gives rule-based silver labels for
the date fields only; silver items are for review queues and smoke tests, and
are kept out of training unless explicitly allowed.
"""
from __future__ import annotations

import json
import re
from datetime import date

from pydantic import BaseModel

from illa.training.prompts import HEARING
from illa.training.schema import ChatExample, Message

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
_DATE = (r"(?P<d>\d{1,2})(?:st|nd|rd|th)?[\s./-]+(?P<m>\d{1,2}|[A-Za-z]{3,9})[\s.,/-]+(?P<y>\d{4}|\d{2})\b")
NEXT_DATE = re.compile(
    rf"(?i)(?:list(?:ed)?|post(?:ed)?|put up|adjourn(?:ed)?|renotify|re-notify|fix(?:ed)?|stand over|"
    rf"next date(?: of hearing)?|come up)[^.\n]{{0,60}}?\b(?:on|to|for|:)\s*(?:the\s+)?{_DATE}")
ORDER_DATE = re.compile(rf"(?i)\b(?:dated?|order dated|date of order)\s*[:\-]?\s*{_DATE}")


class HearingUpdate(BaseModel):
    order_date: str | None = None
    next_date: str | None = None
    purpose_of_next_date: str | None = None
    appearances: list[str] = []
    directions: list[str] = []
    interim_relief: str | None = None
    status: str | None = None


def _iso(m: re.Match) -> str | None:
    mon = m.group("m")
    month = int(mon) if mon.isdigit() else _MONTHS.get(mon.lower()) or next(
        (v for k, v in _MONTHS.items() if k.startswith(mon.lower()[:3])), None)
    year = int(m.group("y"))
    year += 2000 if year < 100 else 0
    try:
        return date(year, month, int(m.group("d"))).isoformat()
    except (TypeError, ValueError):
        return None


def weak_label(order_text: str) -> HearingUpdate:
    nd = NEXT_DATE.search(order_text)
    od = ORDER_DATE.search(order_text)
    return HearingUpdate(next_date=_iso(nd) if nd else None, order_date=_iso(od) if od else None)


def hearing_example(eid: str, order_text: str, update: HearingUpdate, source: str = "manual",
                    license_: str = "") -> ChatExample:
    return ChatExample(
        id=eid, task="hearing_update", group=eid, source=source, license=license_,
        messages=[Message(role="system", content=HEARING),
                  Message(role="user", content=f"Court order:\n\n{order_text.strip()}"),
                  Message(role="assistant", content=json.dumps(update.model_dump(), ensure_ascii=False, indent=2))])
