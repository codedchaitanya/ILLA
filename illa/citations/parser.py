"""Find statute and case citations in Indian legal text.

Statute forms handled: "u/s 302 r/w 34 IPC", "Sections 323/325/34 IPC",
"Sec. 103(1) BNS", "Section 138 of the Negotiable Instruments Act, 1881",
"Article 21 of the Constitution", "s.438 Cr.P.C.".

Case forms handled: AIR 1980 SC 898, (2014) 8 SCC 273, 2023 INSC 512,
2021 SCC OnLine SC 123, 2024:DHC:1234 (High Court neutral citations),
plus "X v. Y" party names when they sit directly before a reporter citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ACT_ALIASES: dict[str, str] = {
    "ipc": "IPC", "i.p.c.": "IPC", "i.p.c": "IPC", "indian penal code": "IPC", "penal code": "IPC",
    "crpc": "CrPC", "cr.p.c.": "CrPC", "cr.p.c": "CrPC", "code of criminal procedure": "CrPC",
    "bns": "BNS", "bharatiya nyaya sanhita": "BNS",
    "bnss": "BNSS", "bharatiya nagarik suraksha sanhita": "BNSS",
    "bsa": "BSA", "bharatiya sakshya adhiniyam": "BSA",
    "evidence act": "IEA", "indian evidence act": "IEA",
    "ni act": "NI", "n.i. act": "NI", "negotiable instruments act": "NI",
    "pocso": "POCSO", "pocso act": "POCSO",
    "protection of children from sexual offences act": "POCSO",
    "constitution": "COI", "constitution of india": "COI",
}
_ALIAS_RE = "|".join(sorted((re.escape(a) for a in ACT_ALIASES), key=len, reverse=True))
_SEC_NUM = r"\d{1,3}[A-Z]{0,2}(?:\(\d+[A-Za-z]?\))*(?:\([a-z]{1,4}\))?"
_SEC_WORD = r"(?:sections?|secs?\.?|ss?\.|u/ss?\.?|under\s+sections?)"
_JOIN = r"(?:\s*(?:/|,|and|&|r/w|read\s+with)\s*)"

STATUTE_RE = re.compile(
    rf"\b{_SEC_WORD}\s*(?P<nums>{_SEC_NUM}(?:{_JOIN}{_SEC_NUM})*)"
    rf"\s*(?:of\s+(?:the\s+)?)?(?P<act>{_ALIAS_RE})(?:,?\s*(?:18|19|20)\d\d)?",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(
    rf"\bArt(?:icle)?s?\.?\s*(?P<nums>\d{{1,3}}[A-Z]?(?:\(\d+\))?(?:{_JOIN}\d{{1,3}}[A-Z]?(?:\(\d+\))?)*)",
    re.IGNORECASE,
)

CASE_PATTERNS: dict[str, str] = {
    "AIR": r"\bAIR\s+(?P<year>(?:19|20)\d\d)\s+(?P<court>SC|[A-Z][A-Za-z]{1,10})\s+(?P<page>\d{1,5})\b",
    "SCC": r"\((?P<year>(?:19|20)\d\d)\)\s+(?P<vol>\d{1,2})\s+SCC\s+(?P<page>\d{1,5})\b",
    "SCC_ONLINE": r"\b(?P<year>(?:19|20)\d\d)\s+SCC\s+OnLine\s+(?P<court>[A-Z][A-Za-z]{1,8})\s+(?P<page>\d{1,6})\b",
    "INSC": r"\b(?P<year>20\d\d)\s+INSC\s+(?P<page>\d{1,5})\b",
    "HC_NEUTRAL": r"\b(?P<year>20\d\d):(?P<court>[A-Z]{2,6}):(?P<page>\d{1,6})(?:-[A-Z]{2,3})?\b",
}
CASE_RES = {k: re.compile(v) for k, v in CASE_PATTERNS.items()}
PARTY_RE = re.compile(
    r"(?P<parties>[A-Z][\w.&'\- ]{1,80}?\s+(?:v\.|vs\.?|versus)\s+[A-Z][\w.&'\- ]{1,80}?)\s*,?\s*$"
)


@dataclass(frozen=True)
class StatuteCitation:
    act: str
    section: str
    raw: str
    start: int
    end: int

    @property
    def key(self) -> str:
        return f"{self.act} {self.section}"


@dataclass(frozen=True)
class CaseCitation:
    reporter: str
    year: int
    page: str
    raw: str
    start: int
    end: int
    volume: str | None = None
    court: str | None = None
    parties: str | None = None

    @property
    def key(self) -> str:
        parts = [self.reporter, str(self.year), self.volume or "", self.court or "", self.page]
        return " ".join(p for p in parts if p)


def _split_nums(nums: str) -> list[str]:
    return [n for n in re.split(rf"{_JOIN}", nums, flags=re.IGNORECASE) if n and n.strip()]


def parse_statutes(text: str) -> list[StatuteCitation]:
    out: list[StatuteCitation] = []
    for m in STATUTE_RE.finditer(text):
        act = ACT_ALIASES[m.group("act").lower().rstrip()]
        for n in _split_nums(m.group("nums")):
            out.append(StatuteCitation(act, n.strip().upper(), m.group(0), m.start(), m.end()))
    for m in ARTICLE_RE.finditer(text):
        for n in _split_nums(m.group("nums")):
            out.append(StatuteCitation("COI", n.strip().upper(), m.group(0), m.start(), m.end()))
    return out


def parse_cases(text: str) -> list[CaseCitation]:
    out: list[CaseCitation] = []
    for reporter, rx in CASE_RES.items():
        for m in rx.finditer(text):
            g = m.groupdict()
            window = text[max(0, m.start() - 160): m.start()]
            window = re.split(r"[;:]|\b(?:See|see|In|in|Also|also|cf\.|Cf\.)\s+", window)[-1]
            pm = PARTY_RE.search(window)
            out.append(
                CaseCitation(
                    reporter=reporter,
                    year=int(g["year"]),
                    page=g["page"],
                    volume=g.get("vol"),
                    court=g.get("court"),
                    raw=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    parties=pm.group("parties").strip() if pm else None,
                )
            )
    out.sort(key=lambda c: c.start)
    return out
