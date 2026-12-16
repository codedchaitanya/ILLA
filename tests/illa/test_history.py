from datetime import date

from illa.law.history import build_history

FOOT = {
    "5.1": "Subs. by Act 22 of 2018, s. 4, for “seven years” (w.e.f. 21-4-2018).",
    "5.2": "Ins. by Act 22 of 2018, s. 4 (w.e.f. 21-4-2018).",
    "5.3": "The words “except the State of Jammu and Kashmir” omitted by Act 34 of 2019, s. 95 (w.e.f. 31-10-2019).",
    "5.4": "Clause (i) omitted by Act 22 of 2018, s. 4 (w.e.f. 21-4-2018).",
    "6.1": "Ins. by Act 13 of 2013, s. 7 (w.e.f. 3-2-2013).",
}


def test_undo_substitution_insertion_and_omission():
    text = ("Punishment\nIt extends to the whole of India ⟦5.3⟧* * *. Imprisonment for "
            "⟦5.1⟧[ten years]⟦5.2⟧[, or for life].")
    h = build_history(text, FOOT, date(1862, 1, 1), date(2024, 7, 1))
    assert h.stopped is None and h.complete_from == date(1862, 1, 1)
    texts = [(v.valid_from, v.valid_to, v.text.split("\n")[1]) for v in h.versions]
    assert texts[0] == (date(2019, 10, 31), date(2024, 7, 1),
                        "It extends to the whole of India * * *. Imprisonment for [ten years][, or for life].")
    assert texts[1][:2] == (date(2018, 4, 21), date(2019, 10, 31))
    assert "except the State of Jammu and Kashmir" in texts[1][2]
    assert texts[2] == (date(1862, 1, 1), date(2018, 4, 21),
                        "It extends to the whole of India except the State of Jammu and Kashmir. Imprisonment for seven years.")
    assert [v.reconstructed for v in h.versions] == [False, True, True]


def test_stops_when_old_words_are_not_given():
    text = "Punishment\n(h) on a pregnant woman; or ⟦5.4⟧* * * (j) on a woman incapable."
    h = build_history(text, FOOT, date(1862, 1, 1), date(2024, 7, 1))
    assert len(h.versions) == 1 and h.versions[0].valid_from == date(2018, 4, 21)
    assert h.complete_from == date(2018, 4, 21) and "not given" in h.stopped


def test_inserted_section_starts_on_its_date():
    text = "⟦6.1⟧[Public servant disobeying direction\n(a) knowingly disobeys any direction.]"
    h = build_history(text, FOOT, date(1862, 1, 1), date(2024, 7, 1), inserted_marker="6.1")
    assert [v.valid_from for v in h.versions] == [date(2013, 2, 3)]
