"""Train/eval contamination checks.

Every training file is checked against every held-out set (BhashaBench, ILLA-Bench,
IL-TUR splits) before a run. Overlap is measured with word n-grams on
normalised text, so light reformatting does not hide a copied question.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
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
    def __init__(self, n: int = 13):
        self.n = n
        self._index: dict[str, set[str]] = {}
        self._sizes: dict[str, int] = {}

    def add_eval(self, items: Iterable[tuple[str, str]]) -> None:
        for eid, text in items:
            grams = {_h(g) for g in ngrams(text, self.n)}
            self._sizes[eid] = len(grams)
            for g in grams:
                self._index.setdefault(g, set()).add(eid)

    def check(self, train_id: str, text: str, threshold: float = 0.5) -> list[Hit]:
        counts: dict[str, int] = {}
        for g in {_h(x) for x in ngrams(text, self.n)}:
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
