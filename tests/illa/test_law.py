from datetime import date
from pathlib import Path

import pytest

from illa.law.correspondence import DEFAULT_SEED, CorrespondenceTable, Relation
from illa.law.date_rules import choose_codes, statute_date_for
from illa.law.models import SectionVersion
from illa.law.store import SectionNotFound, StatuteStore

LAW_DIR = Path(__file__).resolve().parents[2] / "data" / "law"


@pytest.fixture()
def store():
    s = StatuteStore.from_dir(LAW_DIR, sections=False)
    s.add_version({"act": "IPC", "section": "377", "title": "Unnatural offences", "valid_from": date(1862, 1, 1),
                   "valid_to": date(2024, 7, 1)})
    s.add_version({"act": "IPC", "section": "302", "title": "Punishment for murder", "valid_from": date(1862, 1, 1),
                   "valid_to": date(2024, 7, 1)})
    s.add_version({"act": "BNS", "section": "103", "title": "Punishment for murder", "valid_from": date(2024, 7, 1)})
    s.add_version({"act": "IPC", "section": "497", "title": "Adultery", "valid_from": date(1862, 1, 1),
                   "valid_to": date(2024, 7, 1)})
    return s


def test_point_in_time_lookup(store):
    r = store.get("I.P.C.", "302", date(2020, 1, 1))
    assert r.version.act == "IPC" and r.enforceable
    with pytest.raises(SectionNotFound):
        store.get("IPC", "302", date(2025, 1, 1))
    assert store.get("BNS", "103", date(2025, 1, 1)).version.title == "Punishment for murder"


def test_judicial_events_apply_from_decision_date(store):
    assert store.get("IPC", "497", date(2017, 1, 1)).enforceable
    assert not store.get("IPC", "497", date(2019, 1, 1)).enforceable
    r = store.get("IPC", "377", date(2019, 1, 1))
    assert r.enforceable and r.events[0].effect.value == "read_down"


def test_overlapping_versions_rejected(store):
    with pytest.raises(ValueError):
        store.add_version({"act": "IPC", "section": "302", "valid_from": date(2000, 1, 1)})
    with pytest.raises(ValueError):
        SectionVersion(act="X", section="1", valid_from=date(2020, 1, 1), valid_to=date(2019, 1, 1))


def test_correspondence_seed():
    t = CorrespondenceTable.load(DEFAULT_SEED)
    assert t.display("IPC", "420") == "IPC 420 (now BNS 318(4))"
    assert "no direct equivalent" in t.display("IPC", "377")
    assert t.to_new("IPC", "377")[0].relation == Relation.NO_EQUIVALENT
    assert t.to_old("BNS", "103")[0].old_section == "302"
    assert t.to_old("BNSS", "482")[0].old_section == "438"
    assert "check manually" in t.display("IPC", "999")
    # Every seed row is unverified until checked against the official table.
    assert len(t.unverified()) == len(t.rows)


def test_date_rules():
    old = choose_codes(date(2023, 5, 1), date(2023, 5, 2))
    assert (old.substantive, old.procedure, old.evidence) == ("IPC", "CrPC", "IEA")
    new = choose_codes(date(2024, 8, 1), date(2024, 8, 2))
    assert (new.substantive, new.procedure, new.evidence) == ("BNS", "BNSS", "BSA")
    mixed = choose_codes(date(2024, 5, 1), date(2024, 7, 10))
    assert (mixed.substantive, mixed.procedure) == ("IPC", "BNSS")
    assert mixed.needs_review
    assert statute_date_for("BNSS", date(2024, 5, 1), date(2024, 7, 10)) == date(2024, 7, 10)
    assert statute_date_for("IPC", date(2024, 5, 1), date(2024, 7, 10)) == date(2024, 5, 1)
