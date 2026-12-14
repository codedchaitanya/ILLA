"""Victim-identity redaction for sexual-offence and child-victim judgments.

BNS s.72 (IPC s.228A) and POCSO s.23 bar disclosing the identity of a victim.
Public judgments sometimes still name the victim, so every judgment that looks
like a sexual-offence or POCSO matter is redacted before it is stored, trained
on, or shown.

The rules here are deliberately cautious and rule-based. A NER model can be
plugged in through ``name_finder`` to catch names the patterns miss.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

PLACEHOLDER = "[VICTIM]"

SEXUAL_OFFENCE_MARKERS = [
    r"\bPOCSO\b",
    r"Protection of Children from Sexual Offences",
    r"\b(?:section|sec\.?|s\.|u/s)\s*(?:376[A-E]{0,2}|354[A-D]?|509|375)\b[^.\n]{0,40}\b(?:IPC|I\.P\.C\.|Penal Code)",
    r"\b(?:section|sec\.?|s\.|u/s)\s*(?:6[3-9]|7[0-9])\b[^.\n]{0,40}\b(?:BNS|Bharatiya Nyaya Sanhita)",
    r"\bprosecutrix\b",
    r"\brape\b",
    r"\bsexual (?:assault|harassment)\b",
]
_MARKER_RE = re.compile("|".join(SEXUAL_OFFENCE_MARKERS), re.IGNORECASE)

_NAME = r"(?:Ms\.?|Mrs\.?|Miss|Kumari|Km\.?|Smt\.?|Master|Baby)?\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
# Phrases that introduce the victim's name.
_INTRO_PATTERNS = [
    rf"\b(?:victim|prosecutrix|survivor|complainant girl|minor girl|minor child|daughter)\s*(?:,\s*)?(?:namely|named|viz\.?|i\.e\.?|called)\s*,?\s*(?P<name>{_NAME})",
    rf"\b(?:the\s+)?(?:victim|prosecutrix)\s*\(\s*(?P<name>{_NAME})\s*\)",
    rf"(?P<name>{_NAME})\s*\(\s*(?:the\s+)?(?:victim|prosecutrix|PW-?\d+\s*/?\s*victim)\s*\)",
]
_INTRO_RE = [re.compile(p) for p in _INTRO_PATTERNS]
_TITLE_WORDS = {"The", "Ms", "Mrs", "Miss", "Kumari", "Km", "Smt", "Master", "Baby", "She", "Her", "He"}


@dataclass
class RedactionResult:
    text: str
    applies: bool
    names: list[str] = field(default_factory=list)
    replacements: int = 0


def is_sensitive(text: str) -> bool:
    return bool(_MARKER_RE.search(text))


def _clean_name(raw: str) -> str | None:
    parts = [p.strip(".") for p in raw.split()]
    parts = [p for p in parts if p not in _TITLE_WORDS]
    if not parts:
        return None
    return " ".join(parts)


def find_victim_names(text: str) -> list[str]:
    names: list[str] = []
    for rx in _INTRO_RE:
        for m in rx.finditer(text):
            n = _clean_name(m.group("name"))
            if n and n not in names:
                names.append(n)
    return names


def redact(
    text: str,
    extra_names: Iterable[str] = (),
    name_finder: Callable[[str], list[str]] | None = None,
    force: bool = False,
) -> RedactionResult:
    """Replace each victim name, and each of its parts, with ``[VICTIM]``.

    Redaction runs only when the text looks like a sexual-offence matter, unless
    ``force`` is set (e.g. for every POCSO court).
    """
    applies = force or is_sensitive(text)
    if not applies:
        return RedactionResult(text=text, applies=False)
    names = find_victim_names(text) + [n for n in extra_names if n]
    if name_finder:
        names += name_finder(text)
    names = list(dict.fromkeys(names))
    tokens: set[str] = set()
    for n in names:
        tokens.add(n)
        tokens.update(p for p in n.split() if len(p) > 2)
    out = text
    count = 0
    for tok in sorted(tokens, key=len, reverse=True):
        out, k = re.subn(rf"\b{re.escape(tok)}\b", PLACEHOLDER, out)
        count += k
    # Collapse "[VICTIM] [VICTIM]" left by multi-part names.
    out = re.sub(rf"{re.escape(PLACEHOLDER)}(?:\s+{re.escape(PLACEHOLDER)})+", PLACEHOLDER, out)
    return RedactionResult(text=out, applies=True, names=names, replacements=count)
