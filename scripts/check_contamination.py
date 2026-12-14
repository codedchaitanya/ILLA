#!/usr/bin/env python3
"""Drop training rows that overlap any held-out set.

  python scripts/check_contamination.py --train data/sft/train.jsonl \
      --eval data/bench/arguments.jsonl bb_legal.jsonl --out data/sft/train.clean.jsonl

Text fields are read from --text-keys (first one present wins).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.evals.contamination import filter_contaminated  # noqa: E402


def _rows(path: Path, keys: list[str]):
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        text = " ".join(str(r[k]) for k in keys if r.get(k))
        yield str(r.get("id", f"{path.name}:{i}")), text, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--text-keys", nargs="+",
                    default=["question", "instruction", "input", "facts", "text", "output"])
    a = ap.parse_args()
    train = list(_rows(a.train, a.text_keys))
    evals = [(eid, t) for p in a.eval for eid, t, _ in _rows(p, a.text_keys)]
    clean, hits = filter_contaminated(((i, t) for i, t, _ in train), evals, a.n, a.threshold)
    keep = set(clean)
    with open(a.out, "w", encoding="utf-8") as fh:
        for i, _, r in train:
            if i in keep:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(train)} train rows, {len(train) - len(clean)} dropped, {len(hits)} overlaps")
    for h in hits[:20]:
        print(f"  {h.train_id} ~ {h.eval_id}: {h.overlap:.2f}")


if __name__ == "__main__":
    main()
