"""Clean text extracted from Supreme Court Reports (SCR) style PDFs.

The AWS Supreme Court PDFs are the official reports: an editorial headnote,
appearances, then the judgment. Pages also carry margin letters (A-H), running
heads and page numbers. Training and evaluation should use the judgment body;
the headnote is kept separately (it is a useful human-written summary).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_BODY_START = re.compile(
    r"(?m)^\s*(?:The Judgment of the Court was delivered by|The (?:Judgment|Order) of the Court was delivered by|"
    r"J\s?U\s?D\s?G\s?M\s?E\s?N\s?T|O\s?R\s?D\s?E\s?R)\s*$"
)
_MARGIN_LETTER = re.compile(r"(?m)^\s*[A-H]\s*$\n?")
_RUNNING_HEAD = re.compile(r"(?m)^\s*(?:SUPREME COURT REPORTS|\[\d{4}\]\s+\d+\s+S\.C\.R\.(?:\s+\d+)?)\s*$\n?")
_PAGE_NO = re.compile(r"(?m)^\s*\d{1,4}\s*$\n?")
_LIGATURES = {"ﬁ ": "fi", "ﬂ ": "fl", "ﬀ ": "ff", "ﬃ ": "ffi", "ﬃ  ": "ffi", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}


@dataclass
class ScrText:
    headnote: str
    body: str
    has_headnote: bool


def strip_page_furniture(text: str) -> str:
    for k in sorted(_LIGATURES, key=len, reverse=True):
        text = text.replace(k, _LIGATURES[k])
    text = _MARGIN_LETTER.sub("", text)
    text = _RUNNING_HEAD.sub("", text)
    text = _PAGE_NO.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_scr(text: str) -> ScrText:
    """Separate the editorial headnote from the judgment body."""
    text = strip_page_furniture(text)
    m = None
    for m in _BODY_START.finditer(text[: max(len(text) // 2, 20000)]):
        pass  # keep the last marker in the first half ("JUDGMENT / ORDER ..." then "JUDGMENT")
    if m is None:
        return ScrText(headnote="", body=text, has_headnote=False)
    return ScrText(headnote=text[: m.start()].strip(), body=text[m.end():].strip(), has_headnote=True)


def paragraphs(body: str) -> list[str]:
    """Numbered paragraphs ("12. ...") of a judgment body; falls back to blank-line blocks."""
    parts = re.split(r"(?m)^(?=\s*\d{1,3}\.\s+\S)", body)
    parts = [re.sub(r"\s*\n\s*", " ", p).strip() for p in parts if p.strip()]
    if len(parts) < 5:
        parts = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    return parts
