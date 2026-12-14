"""Metrics used by the harness. Pure Python so they run anywhere."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Iterable

_LETTER_PATTERNS = [
    r"(?:final answer|answer|correct option|option)\s*(?:is|:)?\s*\(?\s*([A-D])\s*\)?(?![A-Za-z])",
    r"^\s*\(?([A-D])\)?[.):\s]",
    r"\b([A-D])\b",
]


def extract_letter(output: str, letters: str = "ABCD") -> str | None:
    """Pull the chosen option letter out of a model's free-text answer."""
    text = output.strip()
    # Drop any thinking block a reasoning model may emit.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for p in _LETTER_PATTERNS:
        for m in re.finditer(p, text, flags=re.IGNORECASE | re.MULTILINE):
            letter = m.group(1).upper()
            if letter in letters:
                return letter
    return None


def accuracy(results: Iterable[bool]) -> float:
    r = list(results)
    return sum(r) / len(r) if r else 0.0


def grouped_accuracy(rows: Iterable[tuple[str, bool]]) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    for key, ok in rows:
        buckets[key].append(ok)
    return {k: {"n": len(v), "accuracy": accuracy(v)} for k, v in sorted(buckets.items())}


def _norm_val(v) -> set[str]:
    if v is None:
        return set()
    if isinstance(v, (list, tuple, set)):
        return {re.sub(r"\s+", " ", str(x)).strip().lower() for x in v if str(x).strip()}
    s = re.sub(r"\s+", " ", str(v)).strip().lower()
    return {s} if s else set()


def field_f1(pred: dict, gold: dict) -> dict[str, float]:
    """Micro precision/recall/F1 over (field, value) pairs. Lists count per element."""
    tp = fp = fn = 0
    for k in set(pred) | set(gold):
        p, g = _norm_val(pred.get(k)), _norm_val(gold.get(k))
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 on word tokens (LCS based)."""
    a, b = _tokens(pred), _tokens(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def token_f1(pred: str, ref: str) -> float:
    a, b = Counter(_tokens(pred)), Counter(_tokens(ref))
    common = sum((a & b).values())
    if common == 0:
        return 0.0
    p, r = common / sum(a.values()), common / sum(b.values())
    return 2 * p * r / (p + r)
