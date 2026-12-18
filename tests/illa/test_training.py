import json
from datetime import date
from pathlib import Path

import pytest

from illa.law.correspondence import DEFAULT_SEED, CorrespondenceTable
from illa.law.store import StatuteStore
from illa.training.builders import exams, hearings, judgments, statutes
from illa.training.mix import build_mix
from illa.training.schema import ChatExample, Message, read_examples, write_examples

from .test_evals import JUDGMENT

SCR = ("X v. STATE\nCriminal law – Held: the eye witness was reliable and the conviction is upheld. " + "Reasons follow. " * 40
       + "\nAppearances:\nA, Adv. for the Appellant.\nJUDGMENT\nKAUL, J.\n" + JUDGMENT)


def _rec(i=1, text=SCR):
    return {"id": f"sc:{i}", "title": "X v. State", "court": "SC", "decision_date": "2023-02-08", "text": text,
            "provenance": {"source": "aws_sc_judgments", "license": "CC-BY-4.0", "attribution": "x"}}


def test_judgment_examples_cover_tasks_and_keep_headnote_out_of_input():
    exs = judgments.build_examples(_rec())
    tasks = sorted(e.task for e in exs)
    assert tasks == ["argue", "argue", "court_reasoning", "rebut", "rebut", "summarise"]
    summ = next(e for e in exs if e.task == "summarise")
    assert "Held:" in summ.messages[-1].content and "Appearances" not in summ.messages[-1].content
    assert "Held:" not in summ.messages[1].content
    arg = next(e for e in exs if e.id.endswith("argue_a"))
    assert "unreliable" in arg.messages[-1].content
    # the answer must not be visible in the prompt
    assert "unreliable" not in arg.messages[1].content
    assert all(e.group == "sc:1" and e.license == "CC-BY-4.0" for e in exs)


def test_schema_rejects_bad_examples():
    with pytest.raises(ValueError):
        ChatExample(id="x", task="argue", messages=[Message(role="user", content="q")])
    with pytest.raises(ValueError):
        ChatExample(id="x", task="argue", messages=[Message(role="user", content="q"),
                                                    Message(role="assistant", content=" ")])


def test_statute_examples_need_full_text_and_verified_mappings():
    s = StatuteStore()
    s.add_version({"act": "BNS", "section": "103", "title": "Punishment for murder", "valid_from": date(2024, 7, 1),
                   "text": "(1) Whoever commits murder shall be punished with death or imprisonment for life, and fine."})
    s.add_version({"act": "BNS", "section": "104", "title": "Title only", "valid_from": date(2024, 7, 1), "text": ""})
    exs = statutes.statute_examples(s)
    assert len(exs) == 1 and "Whoever commits murder" in exs[0].messages[-1].content
    table = CorrespondenceTable.load(DEFAULT_SEED)
    assert statutes.mapping_examples(table) == []  # the seed is unverified
    assert len(statutes.mapping_examples(table, include_unverified=True)) == len(table.rows)


def test_hearing_weak_label_and_example():
    order = "Order dated 05.03.2025. Counsel for the petitioner seeks time. List on 12th April, 2025 for arguments."
    u = hearings.weak_label(order)
    assert (u.order_date, u.next_date) == ("2025-03-05", "2025-04-12")
    ex = hearings.hearing_example("h1", order, u)
    assert json.loads(ex.messages[-1].content)["next_date"] == "2025-04-12" and ex.adapter == "hearing"


def test_exam_example_needs_explanation():
    opts = {"A": "Theft", "B": "Murder"}
    assert exams.exam_example("e1", "Section 302 IPC deals with?", opts, "B", "") is None
    ex = exams.exam_example("e1", "Section 302 IPC deals with?", opts, "B",
                            "Section 302 IPC prescribes the punishment for murder, defined in section 300.")
    assert ex.messages[-1].content.endswith("Answer: B. Murder")


def test_mix_filters_caps_and_splits_by_group(tmp_path):
    exs = []
    for i in range(40):
        exs += judgments.build_examples(_rec(i, SCR.replace("village well", f"village well number {i}")))
    opts = {"A": "x", "B": "y"}
    exs += [exams.exam_example(f"e{i}", f"Question {i} about section 302 IPC?", opts, "A",
                               "A long enough explanation of why option A is the right answer here.")
            for i in range(50)]
    secret = "The benchmark question asks whether a registered sale deed can be cancelled by a later unilateral deed of the vendor alone"
    exs.append(ChatExample(id="leak", task="statute_qa", messages=[Message(role="user", content=secret + "?"),
                                                                   Message(role="assistant", content="No.")]))
    heldout = [("bench:1", secret)]
    train, val, rep = build_mix(exs, "litigation", heldout, exam_share=0.1, val_fraction=0.2)
    assert rep.dropped_contaminated == 1
    exam_n = rep.by_task.get("exam_mcq", 0)
    assert 0 < exam_n <= 0.1 * rep.kept + 1 and rep.dropped_exam_cap > 0
    assert not ({e.group for e in train} & {e.group for e in val})
    assert all(e.adapter == "litigation" for e in train + val)
    write_examples(train, tmp_path / "train.jsonl")
    assert len(read_examples(tmp_path / "train.jsonl")) == len(train)


def test_trainer_dry_run_checks(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("train", Path(__file__).resolve().parents[2] / "training" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.load_config(Path(__file__).resolve().parents[2] / "training/configs/qwen35_9b_litigation.yaml",
                          {"data_dir": str(tmp_path)})
    with pytest.raises(FileNotFoundError):
        mod.check_data(cfg)
    exs = judgments.build_examples(_rec())
    write_examples([e for e in exs if e.adapter == "litigation"], tmp_path / "train.jsonl")
    assert mod.check_data(cfg)["train"] == 2
    write_examples(exs, tmp_path / "train.jsonl")
    with pytest.raises(ValueError):
        mod.check_data(cfg)


def test_smoke_config_and_helpers():
    import pytest

    from illa.training.schema import ChatExample, Message
    from training.train import fits, load_config, pick_precision

    cfg = load_config(Path("training/configs/smoke_t4.yaml"))
    assert cfg["train"]["max_steps"] > 0 and cfg["max_example_chars"]

    assert pick_precision("auto", bf16_native=False) == "fp16"
    assert pick_precision("auto", bf16_native=True) == "bf16"
    assert pick_precision("fp16", bf16_native=True) == "fp16"
    with pytest.raises(ValueError):
        pick_precision("fp8", bf16_native=True)

    ex = ChatExample(id="a", task="statute_qa", group="g",
                     messages=[Message(role="user", content="x" * 60),
                               Message(role="assistant", content="y" * 60)])
    assert fits(ex, None) and fits(ex, 200) and not fits(ex, 100)


def test_smoke_notebook_is_valid_and_calls_existing_files():
    import json
    import re

    nb = json.loads(Path("notebooks/kaggle_smoke_test.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for path in set(re.findall(r"(?:scripts|training)/[\w/]+\.(?:py|yaml)", src)):
        assert Path(path).exists(), path
