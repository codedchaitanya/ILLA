#!/usr/bin/env python3
"""Build training files for one adapter from the judgment corpus and the law data.

  python scripts/build_training_data.py --adapter litigation --corpus data/corpus/sc/*.jsonl \
      --heldout data/bench/arguments.jsonl --out data/sft/litigation

Writes train.jsonl, validation.jsonl and report.json. Judgments used in a
held-out set are dropped by the contamination check.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.law.correspondence import CorrespondenceTable  # noqa: E402
from illa.law.store import StatuteStore  # noqa: E402
from illa.taxonomy import tag  # noqa: E402
from illa.training.builders import judgments, statutes  # noqa: E402
from illa.training.mix import build_mix  # noqa: E402
from illa.training.schema import read_examples, write_examples  # noqa: E402


def _heldout(paths: list[Path]) -> list[tuple[str, str]]:
    keys = ["question", "facts", "reference_arguments", "court_analysis", "text"]
    out = []
    for p in paths:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                out.append((str(r.get("id", f"{p.name}:{i}")), " ".join(str(r[k]) for k in keys if r.get(k))))
    return out


BHASHABENCH = Path("data/bench/bhashabench/bhashabench_legal.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", choices=["litigation", "arguments", "hearing"], required=True)
    ap.add_argument("--corpus", type=Path, nargs="*", default=[])
    ap.add_argument("--law-dir", type=Path, default=Path("data/law"))
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="ready ChatExample JSONL files (exams, hearings)")
    ap.add_argument("--heldout", type=Path, nargs="*", default=[],
                    help=f"held-out JSONL files; {BHASHABENCH} is added when present")
    ap.add_argument("--exam-share", type=float, default=0.08)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if BHASHABENCH.exists() and BHASHABENCH not in a.heldout:
        a.heldout.append(BHASHABENCH)
    elif not BHASHABENCH.exists():
        print(f"warning: {BHASHABENCH} not found; run scripts/fetch_bhashabench.py so training "
              "rows that overlap BhashaBench-Legal are dropped", file=sys.stderr)

    examples = []
    for path in a.corpus:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rec.setdefault("practice_area", (tag("\n".join(rec.get("pages") or [])) or [None])[0])
                examples += judgments.build_examples(rec)
    if a.law_dir.exists():
        examples += statutes.statute_examples(StatuteStore.from_dir(a.law_dir))
        seed = a.law_dir / "correspondence.csv"  # the verified official table, once added
        if seed.exists():
            examples += statutes.mapping_examples(CorrespondenceTable.load(seed))
    for path in a.extra:
        examples += read_examples(path)

    train, val, report = build_mix(examples, a.adapter, _heldout(a.heldout), a.exam_share,
                                   val_fraction=a.val_fraction)
    write_examples(train, a.out / "train.jsonl")
    write_examples(val, a.out / "validation.jsonl")
    (a.out / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
