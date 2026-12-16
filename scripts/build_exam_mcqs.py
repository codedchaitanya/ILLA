#!/usr/bin/env python3
"""Build exam-style MCQs from the statutes and the official correspondence table,
drop any that overlap a held-out set, and report the overlap.

  python scripts/build_exam_mcqs.py --out data/sft/exam_mcq.jsonl \
      --heldout data/bench/bhashabench/bhashabench_legal.jsonl

The output is ChatExample JSONL; pass it to build_training_data.py with --extra,
where the mixer caps exam items at --exam-share (8% by default).

Overlap is checked twice, as the mixer does and more strictly: the question stem
alone and the stem with its options, each against the held-out question with and
without its options. An item that hits either check is dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.evals.contamination import ContaminationIndex  # noqa: E402
from illa.law.correspondence import CorrespondenceTable  # noqa: E402
from illa.law.store import StatuteStore  # noqa: E402
from illa.training.builders import statute_mcq  # noqa: E402
from illa.training.schema import write_examples  # noqa: E402

BHASHABENCH = Path("data/bench/bhashabench/bhashabench_legal.jsonl")


def _chapters(law_dir: Path) -> dict[tuple[str, str], str]:
    out = {}
    for line in (law_dir / "sections.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("chapter"):
                out[(r["act"], r["section"])] = str(r["chapter"])
    return out


def _heldout(paths: list[Path]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    stems, full = [], []
    for p in paths:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("id", f"{p.name}:{i}"))
            q = str(r.get("question") or r.get("text") or "")
            opts = " ".join(str(r.get(f"option_{c}") or "") for c in "abcd")
            stems.append((rid, q))
            full.append((rid, f"{q} {opts}"))
    return stems, full


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--law-dir", type=Path, default=Path("data/law"))
    ap.add_argument("--heldout", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, help="JSON report (default: next to --out)")
    a = ap.parse_args()
    if BHASHABENCH.exists() and BHASHABENCH not in a.heldout:
        a.heldout.append(BHASHABENCH)
    if not a.heldout:
        sys.exit(f"no held-out set: run scripts/fetch_bhashabench.py first (expected {BHASHABENCH})")

    store = StatuteStore.from_dir(a.law_dir)
    table_path = a.law_dir / "correspondence.csv"
    table = CorrespondenceTable.load(table_path) if table_path.exists() else None
    items = statute_mcq.build(store, table, _chapters(a.law_dir))

    stems, full = _heldout(a.heldout)
    i_stem, i_full = ContaminationIndex(), ContaminationIndex()
    i_stem.add_eval(stems)
    i_full.add_eval(full)
    kept, dropped = [], []
    for ex in items:
        user = next(m.content for m in ex.messages if m.role == "user")
        stem = user.split("\n", 1)[0]
        h = i_stem.check(ex.id, stem) or i_full.check(ex.id, user.rsplit("\n\n", 1)[0])
        (dropped if h else kept).append((ex, h[0] if h else None))

    write_examples([e for e, _ in kept], a.out)
    kind = lambda e: e.id.split(":")[1]  # noqa: E731
    report = {
        "generated": len(items),
        "kept": len(kept),
        "dropped_overlap": len(dropped),
        "overlap_rate": round(len(dropped) / max(len(items), 1), 4),
        "heldout": [str(p) for p in a.heldout],
        "heldout_items": len(stems),
        "by_kind": {k: {"generated": v, "dropped": sum(kind(e) == k for e, _ in dropped)}
                    for k, v in sorted(Counter(kind(e) for e in items).items())},
        "by_act": dict(sorted(Counter(e.id.split(":")[2] for e, _ in kept).items())),
        "answer_letters": dict(sorted(Counter(e.messages[-1].content.rsplit("Answer: ", 1)[1][0]
                                              for e, _ in kept).items())),
        "dropped_examples": [{"id": e.id, "heldout_id": h.eval_id, "overlap": round(h.overlap, 2)}
                             for e, h in dropped[:50]],
    }
    rp = a.report or a.out.with_suffix(".report.json")
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped_examples"}, indent=2))


if __name__ == "__main__":
    main()
