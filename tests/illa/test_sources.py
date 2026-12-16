import io
import tarfile
from datetime import date

import pytest

from illa.provenance import Provenance
from illa.sources import aws_judgments as aws
from illa.sources.india_code import parse_act, to_section_versions


def test_provenance_rejects_unknown_source():
    with pytest.raises(ValueError):
        Provenance.for_source("indian_kanoon")
    assert Provenance.for_source("aws_sc_judgments").license == "CC-BY-4.0"


def test_sc_urls():
    assert aws.sc_tar_url(2023) == (
        "https://indian-supreme-court-judgments.s3.amazonaws.com/data/tar/year=2023/english/english.tar"
    )
    assert aws.sc_metadata_url(2023).endswith("metadata/parquet/year=2023/metadata.parquet")


def test_tar_parts_from_index():
    assert aws.tar_parts_from_index({}) == ["english.tar"]
    assert aws.tar_parts_from_index({"parts": ["part-0.tar", {"name": "part-1.tar"}]}) == [
        "part-0.tar",
        "part-1.tar",
    ]


def test_parse_list_objects():
    xml = """<?xml version="1.0"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>true</IsTruncated>
  <Contents><Key>data/tar/a.tar</Key><Size>10</Size></Contents>
  <NextContinuationToken>tok</NextContinuationToken>
</ListBucketResult>"""
    objs, token = aws.parse_list_objects(xml)
    assert objs[0]["key"] == "data/tar/a.tar" and token == "tok"


def test_safe_extract_blocks_traversal(tmp_path):
    tar_path = tmp_path / "t.tar"
    with tarfile.open(tar_path, "w") as tf:
        for name in ["ok/a.pdf", "../evil.pdf", "notes.txt"]:
            data = b"%PDF-1.4 fake"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    out = aws.safe_extract_pdfs(tar_path, tmp_path / "out")
    assert [p.name for p in out] == ["a.pdf"]
    assert not (tmp_path / "evil.pdf").exists()


ACT_TEXT = """THE BHARATIYA NYAYA SANHITA, 2023
ARRANGEMENT OF SECTIONS
1. Short title, commencement and application.
2. Definitions.
CHAPTER I
PRELIMINARY
1. Short title, commencement and application.—(1) This Act may be called the Bharatiya Nyaya Sanhita, 2023.
2. Definitions.—In this Sanhita, unless the context otherwise requires,—
(1) "act" denotes as well a series of acts.
CHAPTER VI
OF OFFENCES AFFECTING THE HUMAN BODY
103. Punishment for murder.—(1) Whoever commits murder shall be punished with death or imprisonment for life.
103A. Example inserted section.— Text.
"""


def test_india_code_parser():
    act = parse_act("BNS", "Bharatiya Nyaya Sanhita", ACT_TEXT)
    assert [s.number for s in act.sections] == ["1", "2", "103", "103A"]
    s103 = act.section("103")
    assert s103.title == "Punishment for murder"
    assert s103.text.startswith("(1) Whoever commits murder")
    assert s103.chapter == "VI"
    recs = to_section_versions(act, date(2024, 7, 1), "https://www.indiacode.nic.in/x")
    assert recs[0]["source"].source == "india_code"


def test_metadata_join_and_dates():
    meta = {"2023_16_872_887": {"title": "X versus Y"}}
    assert aws.metadata_for(meta, "2023_16_872_887_EN")["title"] == "X versus Y"
    assert aws.normalise_date("30-11-2023") == "2023-11-30"
    assert aws.normalise_date(None) is None


def test_scr_cleaning():
    from illa.sources.cleaning import paragraphs, split_scr

    text = ("A\nB\n312\nSUPREME COURT REPORTS\n[2023] 2 S.C.R.\nX v. Y\nInsurance – Held: claim was late.\n"
            "Appearances:\nA, Adv. for the Appellant.\nJUDGMENT\nKAUL, J.\n1. Leave granted.\n2. The facts are short.\n"
            "3. More.\n4. More.\n5. Appeal allowed.\n")
    scr = split_scr(text)
    assert scr.has_headnote and "Held" in scr.headnote and "SUPREME COURT REPORTS" not in scr.headnote
    assert scr.body.startswith("KAUL, J.")
    assert len(paragraphs(scr.body)) == 6
