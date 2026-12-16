#!/usr/bin/env python3
"""Download BhashaBench-Legal (gated) at a pinned revision and export it for the evals.

  export HF_TOKEN=...   # a read token whose account accepted the dataset terms
  python scripts/fetch_bhashabench.py

Writes to data/bench/bhashabench/ (git-ignored; the dataset is gated, so it is
not committed):

  English.parquet, Hindi.parquet   the files as published
  bhashabench_legal.jsonl          one row per item; language as a name
                                   ("English", "Hindi"). The contamination
                                   scripts read its "question" field.
  manifest.json                    revision, sha256 and row counts

The run fails if a column the runner needs is missing or an answer is not A-D.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.evals import bhashabench as bb  # noqa: E402

REQUIRED = ("id", "question", "option_a", "option_b", "option_c", "option_d",
            "correct_answer", "language", "subject_domain", "question_type")


def _get(url: str, token: str, dest: Path) -> str:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            sys.exit(f"HTTP {e.code}: the token was refused. Check HF_TOKEN and accept the terms on "
                     f"https://huggingface.co/datasets/{bb.HF_DATASET} with the same account.")
        raise
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/bench/bhashabench"))
    ap.add_argument("--revision", default=bb.HF_REVISION)
    a = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Create a read token on huggingface.co and export it.")
    import pandas as pd

    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": bb.HF_DATASET, "revision": a.revision, "license": "CC-BY-4.0", "files": {}}
    rows: list[dict] = []
    for config in bb.HF_CONFIGS:
        url = (f"https://huggingface.co/datasets/{bb.HF_DATASET}/resolve/{a.revision}/"
               f"{config}/test-00000-of-00001.parquet")
        dest = a.out / f"{config}.parquet"
        sha = _get(url, token, dest)
        df = pd.read_parquet(dest)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            sys.exit(f"{config}: columns missing {missing}; update ColumnMap in illa/evals/bhashabench.py")
        bad = df[~df["correct_answer"].astype(str).str.strip().str.upper().isin(list("ABCD"))]
        if len(bad):
            sys.exit(f"{config}: {len(bad)} answers outside A-D, e.g. {bad['correct_answer'].head(3).tolist()}")
        manifest["files"][f"{config}.parquet"] = {"sha256": sha, "rows": len(df)}
        rows.extend(df.to_dict("records"))

    ids = Counter(str(r["id"]) for r in rows)
    dup_ids = sum(c - 1 for c in ids.values() if c > 1)
    with open(a.out / "bhashabench_legal.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            r = {k: (None if pd.isna(v) else v) for k, v in r.items()}
            r["language"] = bb.language_name(r["language"])
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest["rows"] = len(rows)
    manifest["duplicate_ids"] = dup_ids
    manifest["by_language"] = dict(Counter(bb.language_name(r["language"]) for r in rows))
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
