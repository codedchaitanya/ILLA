#!/usr/bin/env python3
"""Download Acts from India Code and build the point-in-time statute files.

  python scripts/fetch_statutes.py                 # all Acts in ACT_SOURCES
  python scripts/fetch_statutes.py --acts BNS IPC  # a subset
  python scripts/fetch_statutes.py --offline       # re-parse cached PDFs only

Writes, for the Acts processed:
  data/law/sections.jsonl     one SectionVersion per section (illa.law.store)
  data/law/amendments.jsonl   amendment footnotes per section, with w.e.f. dates
  data/law/statute_sources.json  file hashes, URLs and parse checks per Act
PDFs are cached in data/cache/india_code/ (not committed).

What a section record means: India Code publishes one consolidated text per
Act (the text in force today, or on the day of repeal), with each amendment
marked and footnoted. That text is valid from the latest amendment that
touched the section (its w.e.f. date). Earlier versions are rebuilt by
undoing the amendments newest first (illa.law.history) and carry
"reconstructed": true. Where a footnote does not give the old words the
rebuild stops, the store raises SectionNotFound for earlier dates, and the
section is listed under history gaps in statute_sources.json.

Needs network access to indiacode.gov.in.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.law import history  # noqa: E402
from illa.law.models import Act, SectionVersion  # noqa: E402
from illa.provenance import Provenance  # noqa: E402
from illa.sources import india_code_pdf as icp  # noqa: E402
from illa.sources.india_code import iter_sections  # noqa: E402
from illa.sources.india_code_portal import ACT_SOURCES, IndiaCodeClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAW = ROOT / "data" / "law"
CACHE = ROOT / "data" / "cache" / "india_code"
# The date from which every section should have a version (project decision).
HISTORY_FROM = date(2016, 1, 1)
SCHEDULE = re.compile(r"(?m)^[ \t]*(?:THE[ \t]+)?(?:[A-Z]+[ \t]+)?SCHEDULE\b")


def load_acts() -> dict[str, Act]:
    acts = {}
    for line in (LAW / "acts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            a = Act(**json.loads(line))
            acts[a.id] = a
    return acts


def num_key(n: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([A-Z]*)", n)
    return (int(m.group(1)), m.group(2)) if m else (0, n)


_NAMELY = re.compile(r"namely\s*:?\s*[—–-]*\s*$", re.I)


def fold_state_amendments(sections: list) -> tuple[list, list[str]]:
    """Keep sections that a State inserted out of the central text.

    India Code prints State amendments under the section they amend:
    "STATE AMENDMENT Gujarat ... after section 379, the following sections
    shall be inserted, namely:—" followed by "379A. Snatching.—...". Those
    headings are parsed like any other; fold them back into the section they
    follow (as part of its State amendment note) when that section's text ends
    with "namely:—" and their numbers are the same section with a letter added.
    """
    out, folded = [], []
    anchor = None
    for s in sections:
        base = re.match(r"\d+", s.number).group(0)
        if anchor and base == re.match(r"\d+", anchor.number).group(0) and s.number != base \
                and re.search(r"[A-Z]$", s.number):
            anchor.text += f"\n{s.number}. {s.title}.—{s.text}"
            folded.append(s.number)
            continue
        anchor = s if _NAMELY.search(s.text) else None
        out.append(s)
    return out, folded


def build_act(act: Act, pdf: Path, url: str) -> tuple[list[dict], list[dict], dict]:
    raw = icp.extract(pdf)
    body = icp.normalise_body(raw.body)
    sections = list(iter_sections(body))
    if not sections:
        raise RuntimeError(f"{act.id}: no sections parsed")
    # Headings with a typesetting slip (no dash, a stray digit) are found again
    # from the arrangement of sections and the Act is parsed once more.
    titles = icp.toc_titles(body, sections[0].start)
    got = {s.number for s in sections}
    missing = [n for n in titles if n not in got]
    repaired: list[str] = []
    if missing:
        body, repaired = icp.repair_missing_headings(body, sections[0].start, missing, titles)
        if repaired:
            sections = list(iter_sections(body))
    sections, state_inserted = fold_state_amendments(sections)
    # The last section runs on into the Schedules; cut it there.
    last = sections[-1]
    m = SCHEDULE.search(last.text)
    if m:
        last.text = last.text[:m.start()].rstrip()

    expected = icp.toc_numbers(body, sections[0].start)
    got = [s.number for s in sections]
    prov = Provenance.for_source("india_code", url).model_dump()
    records, amend_rows = [], []
    gaps = []
    for s in sections:
        # An inserted section carries its marker in the heading, so read
        # markers from the title as well as the text.
        head = " ".join(s.title.split())
        marked = head + "\n" + s.text
        sa = icp.attach_footnotes(marked, raw.footnotes)
        hm = icp.MARKER_TOKEN.match(head)
        inserted = None
        if hm:
            key = f"{hm.group(1)}.{hm.group(2)}"
            if key in raw.footnotes and history.action(raw.footnotes[key]) == "ins":
                inserted = key
        hist = history.build_history(marked, raw.footnotes, act.commenced or date(act.year, 1, 1),
                                     act.repealed, inserted)
        for v in hist.versions:
            title_line, _, body_text = v.text.partition("\n")
            rec = SectionVersion(
                act=act.id, section=s.number, title=title_line.lstrip("[").rstrip("]").strip(),
                text=body_text.strip(), valid_from=v.valid_from, valid_to=v.valid_to,
                amended_by=v.amended_by,
            ).model_dump(mode="json")
            rec["source"] = prov
            rec["chapter"] = s.chapter
            rec["reconstructed"] = v.reconstructed
            records.append(rec)
        if hist.stopped and hist.stopped != "inserted" and hist.complete_from and hist.complete_from > HISTORY_FROM:
            gaps.append({"act": act.id, "section": s.number, "from": hist.complete_from.isoformat(),
                         "reason": hist.stopped})
        if sa.amendments:
            amend_rows.append({"act": act.id, "section": s.number,
                               "amendments": [a.as_dict() for a in sa.amendments],
                               "rebuilt": hist.steps})
    report = {
        "pages": raw.pages,
        "sections_parsed": len(got),
        "toc_sections": len(expected),
        "missing_vs_toc": [n for n in expected if n not in set(got)],
        "not_in_toc": [n for n in got if expected and n not in set(expected)],
        "headings_repaired_from_toc": repaired,
        "state_inserted_sections_folded": state_inserted,
        "footnotes": len(raw.footnotes),
        "sections_with_amendments": len(amend_rows),
        "versions": len(records),
        "earlier_versions_rebuilt": sum(1 for r in records if r["reconstructed"]),
        f"history_gaps_after_{HISTORY_FROM.isoformat()}": gaps,
        "sections_amended_since_2016": sum(
            1 for r in amend_rows if any((a["wef"] or "") >= "2016-01-01" for a in r["amendments"])),
    }
    return records, amend_rows, report


def portal_check(client: IndiaCodeClient, act_ic_id: str | None, got: list[str]) -> dict:
    """Compare with the portal's own section index (Acts in force only)."""
    if not act_ic_id:
        return {}
    idx = client.act_sections(act_ic_id)
    nums = {str(x.get("dc.identifier.section_number", "")).strip() for x in idx}
    nums.discard("")
    return {"portal_sections": len(nums),
            "missing_vs_portal": sorted(nums - set(got), key=num_key),
            "not_on_portal": sorted(set(got) - nums, key=num_key)}


def merge_jsonl(path: Path, rows: list[dict], acts: set[str]) -> None:
    """Replace the rows for ``acts`` and keep the others."""
    kept = []
    if path.exists():
        kept = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip() and json.loads(l)["act"] not in acts]
    allrows = kept + rows
    allrows.sort(key=lambda r: (r["act"], num_key(r["section"]), r.get("valid_from", "")))
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allrows), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", nargs="*", default=list(ACT_SOURCES))
    ap.add_argument("--offline", action="store_true", help="parse cached PDFs, no downloads")
    a = ap.parse_args()

    acts = load_acts()
    client = IndiaCodeClient()
    src_path = LAW / "statute_sources.json"
    sources = json.loads(src_path.read_text()) if src_path.exists() else {}
    all_secs, all_amend = [], []
    for aid in a.acts:
        src = ACT_SOURCES[aid]
        if a.offline:
            info = sources[aid]
            pdf, url = CACHE / f"{aid}.pdf", info["url"]
        else:
            d = client.download_pdf(src, CACHE)
            pdf, url = d.path, d.url
            info = {"item_url": d.item_url, "url": url, "file": d.file_name, "sha256": d.sha256,
                    "portal_title": d.metadata.get("name"),
                    "india_code_act_id": d.metadata.get("dc.identifier.act_id"),
                    "enforcement_date": d.metadata.get("dc.date.enforcement_date")}
        secs, amend, report = build_act(acts[aid], pdf, url)
        if not a.offline and aid != "CrPC":  # CrPC comes from a state page; no central index
            report.update(portal_check(client, info.get("india_code_act_id"), [r["section"] for r in secs]))
        info["check"] = report
        sources[aid] = info
        all_secs += secs
        all_amend += amend
        print(f"{aid}: {report['sections_parsed']} sections (TOC {report['toc_sections']}), "
              f"missing vs TOC {len(report['missing_vs_toc'])}, "
              f"amended since 2016: {report['sections_amended_since_2016']}")
    merge_jsonl(LAW / "sections.jsonl", all_secs, set(a.acts))
    merge_jsonl(LAW / "amendments.jsonl", all_amend, set(a.acts))
    src_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
