#!/usr/bin/env python3
"""Download the official BPR&D correspondence tables and build
data/law/correspondence.csv (IPC→BNS, CrPC→BNSS, IEA→BSA).

  python scripts/fetch_correspondence.py
  python scripts/fetch_correspondence.py --offline   # re-parse cached PDFs

Also writes data/law/correspondence_report.json: per table, the file hash,
row counts, and the old sections that the official table does not list.
Those are left out of the CSV rather than guessed: some were repealed long
ago or dropped (IPC 124A, 377, 497), but some are gaps in the table itself
(it lists IPC 142 against BNS 189(2) but never IPC 143), so each needs a
person to check it. Lookups for them say "mapping not in table".

Needs sections.jsonl from scripts/fetch_statutes.py for the coverage checks,
and network access to bprd.mha.gov.in.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from illa.sources import bprd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAW = ROOT / "data" / "law"
CACHE = ROOT / "data" / "cache" / "bprd"


def num_key(s: str) -> tuple:
    m = re.match(r"(\d+)([A-Z]*)(.*)", s)
    return (int(m.group(1)), m.group(2), m.group(3)) if m else (10**6, s, "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    sections: dict[str, list[str]] = {}
    sec_file = LAW / "sections.jsonl"
    if sec_file.exists():
        for line in sec_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            acts = sections.setdefault(r["act"], [])
            if r["section"] not in acts:  # one entry per section, not per version
                acts.append(r["section"])

    all_rows, report = [], {}
    for key, spec in bprd.TABLES.items():
        url = bprd.url_for(spec)
        pdf = CACHE / spec.file.replace(" ", "_")
        if not a.offline:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            pdf.write_bytes(r.content)
        rows = bprd.read_rows(pdf, spec)
        out, skipped = bprd.mapping_rows(rows, spec, url)
        olds = {r["old_section"] for r in out if r["old_section"]}
        news = {re.match(r"\d+[A-Z]*", r["new_section"]).group(0) for r in out if re.match(r"\d", r["new_section"])}
        old_secs, new_secs = sections.get(spec.old_act, []), sections.get(spec.new_act, [])
        report[key] = {
            "url": url,
            "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
            "table_rows": len(rows),
            "csv_rows": len(out),
            "unreadable_rows": skipped,
            "relations": {k: sum(1 for r in out if r["relation"] == k) for k in sorted({r["relation"] for r in out})},
            "new_sections_not_in_table": [s for s in new_secs if s not in news],
            "old_sections_not_in_table": [s for s in old_secs
                                          if s not in olds and not any(o.startswith(s + "(") for o in olds)],
            "old_sections_not_in_statute": sorted((o for o in olds if old_secs and o.split("(")[0] not in old_secs),
                                                  key=num_key),
        }
        all_rows += out
        rep = report[key]
        print(f"{key}: {len(out)} rows; old sections not in the table: {len(rep['old_sections_not_in_table'])}; "
              f"new sections not in the table: {len(rep['new_sections_not_in_table'])}")

    all_rows.sort(key=lambda r: (r["new_act"], num_key(r["new_section"]), num_key(r["old_section"] or "")))
    with open(LAW / "correspondence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=bprd.CSV_FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    (LAW / "correspondence_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
