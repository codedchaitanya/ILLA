"""India Code and BPR&D parsing, plus checks on the committed statute data."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from illa.law.correspondence import OFFICIAL_TABLE, CorrespondenceTable, Relation
from illa.law.store import SectionNotFound, StatuteStore
from illa.sources import bprd
from illa.sources import india_code_pdf as icp
from illa.sources.india_code import iter_sections

LAW = Path(__file__).resolve().parents[2] / "data" / "law"


# ---------------------------------------------------------------- parsing

def test_sections_keep_increasing_numbers_and_wrapped_titles():
    text = (
        "1. Short title.—This Act may be called the Test Act.\n"
        "468. Stray line from a footnote.—that must not swallow what follows.\n"
        "2. Definitions.—In this Act, unless the context otherwise requires.\n"
        "3. Making or possessing counterfeit seal, etc., with intent to commit forgery punishable under section\n"
        "467.—Whoever makes any seal.\n"
        "4. [Definition of “Queen”.] Omitted by the A. O. 1950.\n"
        "[5. Omitted.]\n"
        "6. Last.—Text.\n"
    )
    secs = list(iter_sections(text))
    assert [s.number for s in secs] == ["1", "2", "3", "4", "5", "6"]
    assert secs[2].title.endswith("punishable under section 467")
    assert secs[3].title == "Definition of “Queen”" and "Omitted" in secs[3].text


def test_inserted_section_markers_move_to_amendments():
    body = icp.normalise_body("⟦9.1⟧[304B. Dowry death.—(1) Where the death ⟦9.2⟧[of a woman].\n255.—Public servant x.—Whoever")
    assert body.startswith("304B. ⟦9.1⟧[Dowry death.—")
    assert "\n255. Public servant" in body
    notes = icp.resolve_ibid({"9.1": "Ins. by Act 43 of 1986, s. 10 (w.e.f. 19-11-1986).",
                              "9.2": "Subs. by s. 11, ibid., for “of the woman”."})
    sa = icp.attach_footnotes(body.split("\n")[0], notes)
    assert "⟦" not in sa.text
    first, second = sa.amendments
    assert (first.amending_act, first.wef, first.kind) == ("Act 43 of 1986", date(1986, 11, 19), "ins")
    assert second.amending_act == "Act 43 of 1986" and second.wef is None


def test_repair_heading_from_table_of_contents():
    body = ("86. Presumption as to foreign records.\n"
            "1. Short title.—x\n"
            "86. Presumption as to foreign records. The Court may presume.\n"
            "1145. Cross-examination as to previous statements in writing.––A witness may be cross-examined\n")
    start = body.index("1. Short")
    titles = {"86": "Presumption as to foreign records",
              "145": "Cross-examination as to previous statements in writing"}
    fixed, done = icp.repair_missing_headings(body, start, ["86", "145"], titles)
    assert done == ["86", "145"]
    assert "86. Presumption as to foreign records.—The Court" in fixed
    assert "\n145. Cross-examination as to previous statements in writing.—A witness" in fixed


def test_bprd_cells():
    assert bprd.split_new("351 (2)/ (3)") == ["351(2)", "351(3)"]
    assert bprd.split_new("2(1)(a)") == ["2(1)(a)"]
    assert bprd.split_new("103 (1)") == ["103(1)"]
    assert bprd.split_old("29 and 29A") == ["29", "29A"]
    assert bprd.split_old("230 to 232, 246") == ["230", "231", "232", "246"]
    assert bprd.split_old("New") == [] and bprd.split_old("-") == []
    assert bprd.classify("No change.", 1, None) == "equivalent"
    assert bprd.classify("IPC section is included as a sub-section in BNS sans heading.", 1, None) == "equivalent"
    assert bprd.classify("Fine increased from ten rupees to one thousand.", 1, None) == "modified"
    assert bprd.classify("Ditto.", 1, "modified") == "modified"
    assert bprd.classify("Newly added.", 0, None) == "new"


# ------------------------------------------------------ committed data

needs_data = pytest.mark.skipif(not (LAW / "sections.jsonl").exists(), reason="run scripts/fetch_statutes.py")


@needs_data
def test_statute_store_loads_and_is_date_aware():
    store = StatuteStore.from_dir(LAW)
    counts: dict[str, int] = {}
    for line in (LAW / "sections.jsonl").read_text(encoding="utf-8").splitlines():
        counts[json.loads(line)["act"]] = counts.get(json.loads(line)["act"], 0) + 1
    assert counts["BNS"] == 358 and counts["BNSS"] == 531 and counts["BSA"] == 170
    r = store.get("IPC", "302", date(2020, 1, 1))
    assert "Whoever commits murder" in r.version.text
    with pytest.raises(SectionNotFound):
        store.get("IPC", "302", date(2024, 8, 1))  # repealed by the BNS
    # CrPC 438(4) was inserted w.e.f. 21-4-2018; the rebuilt 2017 text has no (4).
    old, new = store.get("CrPC", "438", date(2017, 1, 1)), store.get("CrPC", "438", date(2019, 1, 1))
    assert "376AB" in new.version.text and "376AB" not in old.version.text
    assert store.get("IEA", "1", date(2017, 1, 1)).version.text.count("except the State of Jammu and Kashmir") == 1
    # IPC 376 lost clause (2)(i) in 2018 and the footnote does not give its
    # words, so no version before 21-4-2018 is stored.
    assert store.get("IPC", "376", date(2019, 1, 1)).version.amended_by == "Act 22 of 2018"
    with pytest.raises(SectionNotFound):
        store.get("IPC", "376", date(2017, 1, 1))


@pytest.mark.skipif(not OFFICIAL_TABLE.exists(), reason="run scripts/fetch_correspondence.py")
def test_official_correspondence_table():
    t = CorrespondenceTable.load()
    assert all(r.verified for r in t.rows)
    assert t.display("IPC", "420") == "IPC 420 (now BNS 318(4))"
    assert t.display("CrPC", "438") == "CrPC 438 (now BNSS 482)"
    assert [m.new_section for m in t.to_new("IPC", "498A")] == ["85", "86"]
    assert all(m.relation == Relation.SPLIT for m in t.to_new("IPC", "498A"))
    assert "not in table" in t.display("IPC", "124A")
    assert {m.old_section for m in t.to_old("BNS", "103")} == {"302"}
