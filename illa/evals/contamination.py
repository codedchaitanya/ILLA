"""Train/eval contamination checks.

Every training file is checked against every held-out set (BhashaBench, ILLA-Bench,
IL-TUR splits) before a run. Overlap is measured with word n-grams on
normalised text, so light reformatting does not hide a copied question.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable


def normalise(text: str) -> str:
    """Lower-case, NFC, punctuation to spaces.

    Letters, combining marks and digits are kept. Python's ``\\w`` drops the
    combining vowel signs of Indic scripts, which would split every Hindi word.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def ngrams(text: str, n: int = 13) -> set[str]:
    toks = normalise(text).split()
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode(), digest_size=8).hexdigest()


@dataclass
class Hit:
    train_id: str
    eval_id: str
    overlap: float  # share of the eval item's n-grams found in the train item


class ContaminationIndex:
    """Index of held-out items, checked against training text.

    Items with at least ``n`` tokens are indexed as ``n``-grams. Shorter items
    (many exam questions are under 13 words) are indexed whole, at their own
    length, so a training passage that quotes the question is still caught.
    Items under ``min_short`` tokens match only a training text that is
    identical after normalisation, since a 3-word phrase says nothing.

    Short items are only looked for in training texts of at most
    ``short_context`` tokens (exam questions, flashcards). In a long judgment a
    short question such as "Section 34 of the Indian Penal Code, 1860" is just a
    citation, and matching it would drop the judgment for nothing.
    """

    def __init__(self, n: int = 13, min_short: int = 6, short_context: int = 300):
        self.n = n
        self.min_short = min_short
        self.short_context = short_context
        self._index: dict[str, set[str]] = {}
        self._sizes: dict[str, int] = {}
        self._lengths: set[int] = set()
        self._exact: dict[str, set[str]] = {}

    def add_eval(self, items: Iterable[tuple[str, str]]) -> None:
        for eid, text in items:
            toks = normalise(text).split()
            if not toks:
                continue
            if len(toks) < self.min_short:
                self._exact.setdefault(_h(" ".join(toks)), set()).add(eid)
                self._sizes[eid] = 1
                continue
            k = min(self.n, len(toks))
            self._lengths.add(k)
            grams = {_h(" ".join(toks[i:i + k])) for i in range(len(toks) - k + 1)}
            self._sizes[eid] = len(grams)
            for g in grams:
                self._index.setdefault(g, set()).add(eid)

    def check(self, train_id: str, text: str, threshold: float = 0.5) -> list[Hit]:
        toks = normalise(text).split()
        counts: dict[str, int] = {}
        for eid in self._exact.get(_h(" ".join(toks)), ()):
            counts[eid] = 1
        grams: set[str] = set()
        for k in self._lengths:
            if k < self.n and len(toks) > self.short_context:
                continue
            grams.update(_h(" ".join(toks[i:i + k])) for i in range(len(toks) - k + 1))
        for g in grams:
            for eid in self._index.get(g, ()):
                counts[eid] = counts.get(eid, 0) + 1
        hits = []
        for eid, c in counts.items():
            ov = c / max(self._sizes[eid], 1)
            if ov >= threshold:
                hits.append(Hit(train_id, eid, ov))
        return sorted(hits, key=lambda h: -h.overlap)


def filter_contaminated(
    train: Iterable[tuple[str, str]],
    evals: Iterable[tuple[str, str]],
    n: int = 13,
    threshold: float = 0.5,
) -> tuple[list[str], list[Hit]]:
    """Return (clean train ids, hits). Train items with any hit are dropped."""
    idx = ContaminationIndex(n)
    idx.add_eval(evals)
    clean, hits = [], []
    for tid, text in train:
        h = idx.check(tid, text, threshold)
        if h:
            hits.extend(h)
        else:
            clean.append(tid)
    return clean, hits
