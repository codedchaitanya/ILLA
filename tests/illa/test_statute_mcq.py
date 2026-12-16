from datetime import date

from illa.law.correspondence import CorrespondenceTable, Mapping, Relation
from illa.law.models import Act
from illa.law.store import StatuteStore
from illa.training.builders import statute_mcq

TEXT = "Whoever does the act described in this section shall be punished with imprisonment and fine, as provided."


def _store():
    s = StatuteStore()
    s.add_act(Act(id="BNS", name="Bharatiya Nyaya Sanhita", year=2023))
    s.add_act(Act(id="IPC", name="Indian Penal Code", year=1860, repealed=date(2024, 7, 1), repealed_by="BNS"))
    for i in range(100, 108):
        s.add_version({"act": "BNS", "section": str(i), "title": f"Offence number {i}",
                       "valid_from": date(2024, 7, 1), "text": f"({i}) {TEXT}"})
        s.add_version({"act": "IPC", "section": str(i + 200), "title": f"Old offence {i}",
                       "valid_from": date(1862, 1, 1), "valid_to": date(2024, 7, 1), "text": f"({i}) {TEXT}"})
    s.add_version({"act": "BNS", "section": "99", "title": "[Omitted]", "valid_from": date(2024, 7, 1), "text": TEXT})
    s.add_version({"act": "BNS", "section": "98", "title": "Offence number 100", "valid_from": date(2024, 7, 1),
                   "text": TEXT})
    return s


def _table(verified=True):
    rows = [Mapping("IPC", str(i + 200), "BNS", str(i), Relation.EQUIVALENT, verified=verified) for i in range(100, 108)]
    rows.append(Mapping("IPC", "300", "BNS", "101", Relation.SPLIT, verified=True))
    return CorrespondenceTable(rows)


def _answer(ex):
    return ex.messages[-1].content.rsplit("Answer: ", 1)[1]


def test_section_mcqs_answer_is_right_and_options_are_distinct():
    exs = statute_mcq.section_mcqs(_store())
    ids = {e.id for e in exs}
    # a repealed Act and an omitted section give no questions; a heading shared by two sections
    # gives no "which section" question but still a "what does it deal with" one
    assert not any(":IPC:" in i or i.endswith(":99") for i in ids)
    assert "mcq:title:BNS:100" not in ids and "mcq:subject:BNS:100" in ids
    for e in exs:
        user = e.messages[1].content
        options = [l[3:] for l in user.splitlines() if l[:3] in ("A. ", "B. ", "C. ", "D. ")]
        assert len(options) == 4 == len(set(options))
        sec = e.id.split(":")[3]
        title = "Offence number 100" if sec == "98" else f"Offence number {sec}"
        want = f"Section {sec}" if e.id.startswith("mcq:title") else title
        assert _answer(e)[3:] == want
        assert TEXT[:40] in e.messages[-1].content and e.license == "" and e.group == f"sec:BNS:{sec}"


def test_mapping_mcqs_use_only_verified_one_to_one_rows():
    s = _store()
    assert statute_mcq.mapping_mcqs(_table(verified=False), s) == []
    exs = statute_mcq.mapping_mcqs(_table(), s)
    # IPC 300 -> BNS 101 is a split, and makes BNS 101 map from two old sections
    assert not any(":101" in e.id or ":IPC:300:" in e.id for e in exs)
    fwd = next(e for e in exs if e.id == "mcq:fwd:IPC:302:BNS:102")
    assert _answer(fwd)[3:] == "Section 102" and "Old offence 102" in fwd.messages[1].content
    rev = next(e for e in exs if e.id == "mcq:rev:IPC:302:BNS:102")
    assert _answer(rev)[3:] == "Section 302" and fwd.group == rev.group == "map:IPC:302"
    assert "before 1 July 2024" in fwd.messages[-1].content


def test_build_is_deterministic():
    a = statute_mcq.build(_store(), _table())
    b = statute_mcq.build(_store(), _table())
    assert [e.model_dump() for e in a] == [e.model_dump() for e in b]
