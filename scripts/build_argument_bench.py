#!/usr/bin/env python3
"""Build draft ILLA-Bench argument items from judgment JSONL files.

  python scripts/build_argument_bench.py data/corpus/sc/2023.jsonl --out data/bench/arguments_draft.jsonl

Items are drafts: each needs a human check before it joins the frozen set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.evals.builders.arguments import build_items  # noqa: E402
from illa.taxonomy import tag  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/bench/arguments_draft.jsonl"))
    ap.add_argument("--max-items", type=int, default=300)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    seen = kept = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for path in a.inputs:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip() or kept >= a.max_items:
                    continue
                rec = json.loads(line)
                seen += 1
                text = "\n\n".join(rec.get("pages") or [])
                rec.setdefault("practice_area", (tag(text) or [None])[0])
                for item in build_items(rec):
                    fh.write(item.model_dump_json() + "\n")
                    kept += 1
    print(f"Read {seen} judgments, wrote {kept} draft items to {a.out}")


if __name__ == "__main__":
    main()
