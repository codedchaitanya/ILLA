"""Assemble a training set for one adapter.

* keeps only the tasks that belong to the adapter
* drops anything that overlaps a held-out set (n-gram check)
* caps exam MCQs at a share of the mix (default 8%)
* optionally caps each task, so one cheap task cannot swamp the rest
* splits train / validation by group, so one judgment never sits on both sides
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from illa.evals.contamination import ContaminationIndex
from illa.training.schema import ChatExample


@dataclass
class MixReport:
    adapter: str
    seen: int = 0
    kept: int = 0
    dropped_contaminated: int = 0
    dropped_exam_cap: int = 0
    dropped_task_cap: int = 0
    dropped_duplicate: int = 0
    train: int = 0
    validation: int = 0
    by_task: dict = field(default_factory=dict)
    by_practice_area: dict = field(default_factory=dict)


def _bucket(group: str, seed: int) -> float:
    h = hashlib.blake2b(f"{seed}:{group}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def build_mix(
    examples: list[ChatExample],
    adapter: str,
    heldout: list[tuple[str, str]] = (),
    exam_share: float = 0.08,
    task_caps: dict[str, int] | None = None,
    val_fraction: float = 0.05,
    seed: int = 13,
    ngram: int = 13,
    overlap_threshold: float = 0.5,
) -> tuple[list[ChatExample], list[ChatExample], MixReport]:
    rep = MixReport(adapter=adapter)
    rng = random.Random(seed)
    pool = [e for e in examples if e.adapter == adapter]
    rep.seen = len(pool)

    seen_ids: set[str] = set()
    uniq = []
    for e in pool:
        if e.id in seen_ids:
            rep.dropped_duplicate += 1
            continue
        seen_ids.add(e.id)
        uniq.append(e)
    pool = uniq

    if heldout:
        idx = ContaminationIndex(ngram)
        idx.add_eval(heldout)
        clean = []
        for e in pool:
            if idx.check(e.id, e.text, overlap_threshold):
                rep.dropped_contaminated += 1
            else:
                clean.append(e)
        pool = clean

    rng.shuffle(pool)
    by_task: dict[str, list[ChatExample]] = defaultdict(list)
    for e in pool:
        by_task[e.task].append(e)
    for task, cap in (task_caps or {}).items():
        if task in by_task and len(by_task[task]) > cap:
            rep.dropped_task_cap += len(by_task[task]) - cap
            by_task[task] = by_task[task][:cap]

    exams = by_task.pop("exam_mcq", [])
    rest = [e for items in by_task.values() for e in items]
    if exams:
        # exams / (exams + rest) <= exam_share
        allowed = int(exam_share * len(rest) / (1 - exam_share)) if exam_share < 1 else len(exams)
        rep.dropped_exam_cap = max(0, len(exams) - allowed)
        rest += exams[:allowed]

    train, val = [], []
    for e in rest:
        (val if _bucket(e.group or e.id, seed) < val_fraction else train).append(e)
    rng.shuffle(train)
    rep.kept, rep.train, rep.validation = len(rest), len(train), len(val)
    rep.by_task = dict(Counter(e.task for e in rest))
    rep.by_practice_area = dict(Counter(e.practice_area or "untagged" for e in rest))
    return train, val, rep
