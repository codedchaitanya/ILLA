from illa.evals import bhashabench as bb
from illa.evals.builders.arguments import build_items, split_judgment
from illa.evals.contamination import filter_contaminated
from illa.evals.metrics import extract_letter, field_f1, rouge_l
from illa.taxonomy import load_areas, tag


def test_extract_letter():
    assert extract_letter("B") == "B"
    assert extract_letter("The correct answer is (C).") == "C"
    assert extract_letter("<think>maybe A</think>Answer: D") == "D"
    assert extract_letter("I am not sure") is None


def test_field_f1():
    gold = {"next_date": "2025-01-10", "orders": ["adjourned", "notice issued"]}
    pred = {"next_date": "2025-01-10", "orders": ["adjourned"], "judge": "X"}
    m = field_f1(pred, gold)
    assert round(m["precision"], 3) == 0.667 and round(m["recall"], 3) == 0.667


def test_rouge_l():
    assert rouge_l("the cat sat", "the cat sat") == 1.0
    assert rouge_l("", "x") == 0.0


def test_bhashabench_runner_with_echo_backend():
    rows = [
        {"id": 1, "question": "Q1", "option_a": "a", "option_b": "b", "option_c": "c", "option_d": "d",
         "correct_answer": "A", "language": "English", "subject_domain": "Criminal"},
        {"id": 2, "question": "Q2", "option_a": "a", "option_b": "b", "option_c": "c", "option_d": "d",
         "correct_answer": "b", "language": "Hindi", "subject_domain": "Civil"},
    ]
    items = bb.to_items(rows)
    assert items[1].answer == "B"
    report, results = bb.run(items, bb.EchoBackend("A"))
    assert report.n == 2 and report.accuracy == 0.5 and report.unparsed == 0
    assert report.by_language["Hindi"]["accuracy"] == 0.0


def test_contamination_filter():
    q = "Which section of the Bharatiya Nyaya Sanhita deals with the punishment for murder of a person"
    train = [("t1", "Reformatted: " + q.upper() + "?"), ("t2", "An entirely different question about cheques and dishonour")]
    clean, hits = filter_contaminated(train, [("e1", q)], n=8)
    assert clean == ["t2"] and hits[0].eval_id == "e1"


JUDGMENT = """1. Leave granted. This appeal arises from the conviction of the appellant.
2. Brief facts are that on 12.03.2019 the deceased was found injured near the village well. """ + "The prosecution examined twelve witnesses and relied on the testimony of PW-3, an eye witness. " * 4 + """
3. Learned counsel for the appellant submitted that the sole eye witness is unreliable. """ + "There are material contradictions and the recovery is doubtful under Section 27 of the Evidence Act. " * 4 + """
4. Learned counsel for the respondent-State supported the judgment of the High Court. """ + "The eye witness is natural and the medical evidence corroborates the ocular version fully. " * 4 + """
5. We have heard learned counsel for the parties and perused the record. """ + "The testimony of PW-3 is consistent and inspires confidence, so the appeal fails. " * 4


def test_argument_builder_splits_sides():
    sp = split_judgment(JUDGMENT)
    assert sp is not None
    assert "unreliable" in sp.side_a and "supported the judgment" in sp.side_b
    assert sp.analysis.startswith("5. We have heard")
    items = build_items({"id": "sc:1", "title": "A v. State", "court": "SC", "text": JUDGMENT,
                         "provenance": {"source": "aws_sc_judgments", "license": "CC-BY-4.0",
                                        "attribution": "x"}})
    assert len(items) == 2
    assert items[0].opposing_arguments == items[1].reference_arguments


def test_argument_builder_skips_unsplittable():
    assert build_items({"id": "x", "text": "Short order. Adjourned."}) == []


def test_taxonomy():
    areas = load_areas()
    assert any(a.id == "cheque_bounce" for a in areas)
    t = tag("Complaint for dishonour of cheque under section 138 of the negotiable instruments act.")
    assert "cheque_bounce" in t


def test_bhashabench_real_columns_and_language_codes():
    # Shape of a row at the pinned revision: ISO language codes and a question_type column.
    row = {"id": "d173", "question": "Which order of the CPC deals with issues?", "option_a": "Order XIV",
           "option_b": "Order XX", "option_c": "Order VII", "option_d": "Order I", "correct_answer": "A",
           "question_type": "Fill in the blanks", "question_level": "Easy", "topic": "Procedural Law",
           "subject_domain": "Civil Litigation & Procedure", "language": "hi"}
    item = bb.to_items([row])[0]
    assert item.language == "Hindi" and item.question_type == "Fill in the blanks"
    report, _ = bb.run([item], bb.EchoBackend("A"))
    assert report.by_question_type["Fill in the blanks"]["accuracy"] == 1.0
    assert bb.language_name("en") == "English" and bb.language_name("Hindi") == "Hindi"


def test_normalise_keeps_hindi_words_whole():
    from illa.evals.contamination import normalise

    assert normalise("A, प्राकृतिक प्रेम और स्नेह!") == "a प्राकृतिक प्रेम और स्नेह"


def test_contamination_catches_short_questions():
    short = "Who appoints the Chief Justice of India?"  # 7 tokens, under the default n of 13
    train = [("t1", "Practice set. Q4. " + short + " Answer: the President, under Article 124."),
             ("t2", "Who appoints the Chief Election Commissioner of India? The President.")]
    clean, hits = filter_contaminated(train, [("e1", short)])
    assert clean == ["t2"] and hits[0].train_id == "t1"


def test_contamination_tiny_items_need_exact_match():
    train = [("t1", "Define tort"), ("t2", "Students often ask us to define tort in one line.")]
    clean, hits = filter_contaminated(train, [("e1", "Define tort.")])
    assert clean == ["t2"] and [h.train_id for h in hits] == ["t1"]


def test_short_questions_ignored_inside_long_documents():
    from illa.evals.contamination import ContaminationIndex

    idx = ContaminationIndex()
    idx.add_eval([("e1", "Section 34 of the Indian Penal Code, 1860")])
    judgment = "The accused were convicted under Section 34 of the Indian Penal Code, 1860. " + "word " * 400
    assert idx.check("j1", judgment) == []
    assert idx.check("q1", "Explain Section 34 of the Indian Penal Code, 1860 with an example.")
