#!/usr/bin/env python3
"""Run BhashaBench-Legal against a model and save the report with its config.

  # local export, sanity floor
  python scripts/run_bhashabench.py --data bb_legal.jsonl --backend echo
  # vLLM on a GPU box, base model or base + adapter
  python scripts/run_bhashabench.py --hf --backend vllm --model Qwen/Qwen3.5-9B [--adapter path]
  # plain transformers, 4-bit (a GPU without vLLM, e.g. a Kaggle T4)
  python scripts/run_bhashabench.py --data bb_legal.jsonl --backend hf --model Qwen/Qwen3.5-9B [--adapter path]
  # an OpenAI-compatible server
  python scripts/run_bhashabench.py --hf --backend openai --base-url http://host:8000/v1 --model name
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: illa/ and training/

from illa.evals import bhashabench as bb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="local JSONL or Parquet export")
    src.add_argument("--hf", action="store_true", help=f"load {bb.HF_DATASET} from the hub")
    ap.add_argument("--split", default="test")
    ap.add_argument("--backend", choices=["echo", "vllm", "hf", "openai"], default="echo")
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--base-url")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--language", help="only this language, e.g. English or Hindi")
    ap.add_argument("--columns", type=json.loads, default={}, help='override ColumnMap, JSON')
    ap.add_argument("--out", type=Path, default=Path("results/bhashabench"))
    a = ap.parse_args()

    rows = bb.load_local(a.data) if a.data else bb.load_hf(a.split)
    cols = bb.ColumnMap(**{k: tuple(v) if k == "options" else v for k, v in a.columns.items()})
    items = bb.to_items(rows, cols)
    if a.language:
        want = bb.language_name(a.language).lower()
        items = [i for i in items if i.language.lower() == want]
    if a.limit:
        items = items[: a.limit]

    if a.backend == "echo":
        backend = bb.EchoBackend()
    elif a.backend == "vllm":
        backend = bb.VLLMBackend(a.model, adapter=a.adapter)
    elif a.backend == "hf":
        backend = bb.HFBackend(a.model, adapter=a.adapter)
    else:
        backend = bb.OpenAICompatBackend(a.base_url, a.model)

    report, results = bb.run(items, backend)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = a.out / f"{backend.name.replace('/', '_')}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(report.to_json(), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2), encoding="utf-8")
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(r.model_dump_json() + "\n")
    print(f"{backend.name}: accuracy {report.accuracy:.4f} on {report.n} items "
          f"({report.unparsed} unparsed). Saved to {out}")


if __name__ == "__main__":
    main()
