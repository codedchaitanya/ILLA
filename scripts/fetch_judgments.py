#!/usr/bin/env python3
"""Download a sample of judgments from the AWS Open Data court datasets.

Examples:
  python scripts/fetch_judgments.py --court sc --years 2022 2023 --limit 200
  python scripts/fetch_judgments.py --court hc --prefix data/tar/year=2023/court=27_1/ --limit 100

Writes data/corpus/<court>/<year>.jsonl with full page text, metadata and
provenance. Sexual-offence judgments are redacted before they are written.
Needs network access to *.amazonaws.com.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from illa.redaction.victim import redact  # noqa: E402
from illa.sources import aws_judgments as aws  # noqa: E402


def redact_record(rec: dict) -> dict:
    joined = "\n\n".join(rec["pages"])
    res = redact(joined)
    if res.applies and res.replacements:
        rec["pages"] = [redact(p, extra_names=res.names, force=True).text for p in rec["pages"]]
        if rec.get("title"):
            rec["title"] = redact(rec["title"], extra_names=res.names, force=True).text
    rec["redacted"] = res.applies
    return rec


def fetch_sc(years: list[int], limit: int, work: Path, out: Path) -> None:
    s = requests.Session()
    for year in years:
        ydir = work / "sc" / str(year)
        index = s.get(aws.sc_tar_index_url(year), timeout=60)
        parts = aws.tar_parts_from_index(index.json() if index.ok else {})
        meta_path = aws.download(aws.sc_metadata_url(year), ydir / "metadata.parquet", s)
        meta = aws.load_sc_metadata(meta_path)
        records, left = [], limit
        for part in parts:
            if left <= 0:
                break
            url = aws.sc_tar_url(year, part=part)
            tar = aws.download(url, ydir / part, s)
            for pdf in aws.safe_extract_pdfs(tar, ydir / "pdf", limit=left):
                records.append(redact_record(aws.build_record(pdf, "SC", "aws_sc_judgments", url, aws.metadata_for(meta, pdf.stem))))
                left -= 1
        n = aws.write_jsonl(records, out / "sc" / f"{year}.jsonl")
        print(f"SC {year}: wrote {n} judgments")


def fetch_hc(prefix: str, limit: int, work: Path, out: Path) -> None:
    s = requests.Session()
    records = []
    for obj in aws.list_objects(aws.HC_BUCKET, prefix, s):
        if len(records) >= limit:
            break
        if not obj["key"].endswith(".tar"):
            continue
        url = f"{aws.bucket_url(aws.HC_BUCKET)}/{obj['key']}"
        tar = aws.download(url, work / "hc" / obj["key"].replace("/", "_"), s)
        for pdf in aws.safe_extract_pdfs(tar, work / "hc" / "pdf", limit=limit - len(records)):
            records.append(redact_record(aws.build_record(pdf, "HC", "aws_hc_judgments", url)))
    name = prefix.strip("/").replace("/", "_").replace("=", "-") or "sample"
    print(f"HC {prefix}: wrote {aws.write_jsonl(records, out / 'hc' / f'{name}.jsonl')} judgments")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--court", choices=["sc", "hc"], required=True)
    ap.add_argument("--years", type=int, nargs="*", default=[2023])
    ap.add_argument("--prefix", default="data/tar/", help="HC object prefix to sample from")
    ap.add_argument("--limit", type=int, default=100, help="max judgments per year (SC) or in total (HC)")
    ap.add_argument("--work", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    a = ap.parse_args()
    if a.court == "sc":
        fetch_sc(a.years, a.limit, a.work, a.out)
    else:
        fetch_hc(a.prefix, a.limit, a.work, a.out)


if __name__ == "__main__":
    main()
