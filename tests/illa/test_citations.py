from datetime import date
from pathlib import Path

from illa.citations.parser import parse_cases, parse_statutes
from illa.citations.verifier import DictCaseIndex, Status, verify
from illa.law.store import StatuteStore

LAW_DIR = Path(__file__).resolve().parents[2] / "data" / "law"


def keys(cits):
    return [c.key for c in cits]


def test_statute_forms():
    assert keys(parse_statutes("convicted u/s 302 r/w 34 IPC")) == ["IPC 302", "IPC 34"]
    assert keys(parse_statutes("under Sections 323/325/34 IPC")) == ["IPC 323", "IPC 325", "IPC 34"]
    assert keys(parse_statutes("Sec. 103(1) BNS")) == ["BNS 103(1)"]
    assert keys(parse_statutes("Section 138 of the Negotiable Instruments Act, 1881")) == ["NI 138"]
    assert keys(parse_statutes("bail under s.438 Cr.P.C.")) == ["CrPC 438"]
    assert keys(parse_statutes("violates Article 21 of the Constitution")) == ["COI 21"]


def test_case_forms():
    text = ("See Maneka Gandhi v. Union of India, AIR 1978 SC 597; Arnesh Kumar v. State of Bihar, "
            "(2014) 8 SCC 273; 2023 INSC 512; 2021 SCC OnLine SC 123; 2024:DHC:1234.")
    cs = parse_cases(text)
    assert [c.reporter for c in cs] == ["AIR", "SCC", "INSC", "SCC_ONLINE", "HC_NEUTRAL"]
    assert cs[1].volume == "8" and cs[1].page == "273"
    assert cs[1].parties == "Arnesh Kumar v. State of Bihar"
    assert cs[0].parties == "Maneka Gandhi v. Union of India"


def _store():
    s = StatuteStore.from_dir(LAW_DIR, sections=False)
    s.add_version({"act": "IPC", "section": "302", "valid_from": date(1862, 1, 1), "valid_to": date(2024, 7, 1)})
    s.add_version({"act": "IPC", "section": "497", "valid_from": date(1862, 1, 1), "valid_to": date(2024, 7, 1)})
    s.add_version({"act": "BNS", "section": "103", "valid_from": date(2024, 7, 1)})
    return s


def test_verifier_layers():
    text = ("The accused is liable under Section 302 IPC [cite:p1]. Section 497 IPC also applies [cite:p9]. "
            "See (2014) 8 SCC 273 and 2099 INSC 1.")
    rep = verify(
        text,
        retrieved={"p1": "Section 302 IPC punishes murder."},
        store=_store(),
        offence_date=date(2020, 3, 1),
        case_index=DictCaseIndex({"SCC 2014 8 273": "arnesh_kumar"}),
    )
    st = {(f.kind, f.target): f.status for f in rep.findings}
    assert st[("grounding", "p1")] == Status.VERIFIED
    assert st[("grounding", "p9")] == Status.UNGROUNDED
    assert st[("statute", "IPC 302")] == Status.VERIFIED
    assert st[("statute", "IPC 497")] == Status.NOT_ENFORCEABLE
    assert st[("case", "SCC 2014 8 273")] == Status.VERIFIED
    assert st[("case", "INSC 2099 1")] == Status.UNVERIFIED
    assert not rep.ok


def test_verifier_uses_offence_date_and_support_checker():
    rep = verify("Murder is punishable under Section 103(1) BNS [cite:p1].",
                 retrieved={"p1": "unrelated passage"}, store=_store(), offence_date=date(2023, 1, 1),
                 support_checker=lambda claim, passage: "murder" in passage.lower())
    st = {(f.kind, f.target): f.status for f in rep.findings}
    assert st[("support", "p1")] == Status.UNSUPPORTED
    # BNS did not exist on the offence date.
    assert st[("statute", "BNS 103(1)")] == Status.UNVERIFIED
