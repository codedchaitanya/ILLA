"""Exam-style MCQs generated from the statute store and the official correspondence table.

Past exam papers (AIBE, CLAT, judicial services) are copyrighted by the bodies
that set them, and the public copies on the Hub are non-commercial, no-derivatives
or unlicensed. So the exam-format training items are built here from material we
can use: the text of the Acts (India Code) and the official BPR&D old-to-new
correspondence table. Each item carries an explanation drawn from the provision
itself, so the model learns why an option is right, not just a letter.

Four kinds of question:

* ``title``  which section deals with a given subject (options are section numbers)
* ``subject`` what a given section deals with (options are section headings)
* ``fwd``    which new-code section corresponds to an old-code section (IPC/CrPC/IEA)
* ``rev``    which old-code section a new-code section replaces

Distractors come from the same Act, from the same chapter where possible, and
never share the correct option's heading. Option order is shuffled with a seed
taken from the item id, so a rebuild gives the same file.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict

from illa.law.correspondence import CorrespondenceTable, Relation
from illa.law.models import SectionVersion
from illa.law.store import StatuteStore
from illa.training.builders.exams import exam_example
from illa.training.schema import ChatExample

LETTERS = "ABCD"
NEW_CODE_START = "1 July 2024"
# What the repeal-and-savings section of each new code keeps under the old one.
SAVINGS = {
    "IPC": ("BNS section 358 saves penalties and proceedings under the IPC, so an offence committed "
            "before 1 July 2024 is still charged under the IPC provision."),
    "CrPC": ("Under BNSS section 531, an appeal, application, trial, inquiry or investigation pending "
             "on 1 July 2024 continues under the CrPC."),
    "IEA": ("Under BSA section 170, an application, trial, inquiry, investigation, proceeding or appeal "
            "pending on 1 July 2024 is dealt with under the Indian Evidence Act."),
}
_SKIP_TITLE = re.compile(r"\b(omitted|repealed|deleted)\b", re.I)


def _rng(key: str) -> random.Random:
    return random.Random(int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16))


def _unit(act_id: str) -> str:
    return "Article" if act_id == "COI" else "Section"


def _excerpt(text: str, limit: int = 600) -> str:
    """The opening of a provision, cut at a sentence or clause end where possible."""
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text).strip()
    text = re.sub(r"(?<=[a-z])\d{1,2}(?=\s)", "", text)  # footnote markers such as "date1"
    star = text.find(" * ")  # editorial notes India Code appends after the provision
    if star > 40:
        text = text[:star].rstrip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for mark in (". ", "; ", ": ", ", "):
        i = cut.rfind(mark)
        if i > limit // 2:
            return cut[: i + 1].rstrip() + " ..."
    return cut.rsplit(" ", 1)[0] + " ..."


def _clean_title(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(2):  # definition headings come as ““Cheque.””
        t = t.strip("“”\"' ").rstrip(".").strip()
    return t


def _num(s: str) -> int:
    m = re.search(r"\d+", s)
    return int(m.group()) if m else 0


def _near(correct: str, pool: list[str], k: int = 12) -> list[str]:
    """The ``k`` options numerically closest to the answer, so a distractor is not trivially far off."""
    pool = [p for p in dict.fromkeys(pool) if p != correct]
    return sorted(pool, key=lambda p: (abs(_num(p) - _num(correct)), p))[:k]


def _options(rng: random.Random, correct: str, pool: list[str]) -> tuple[dict[str, str], str] | None:
    pool = [p for p in dict.fromkeys(pool) if p != correct]
    if len(pool) < 3:
        return None
    opts = rng.sample(pool, 3) + [correct]
    rng.shuffle(opts)
    return dict(zip(LETTERS, opts)), LETTERS[opts.index(correct)]


def _current(store: StatuteStore) -> dict[str, list[SectionVersion]]:
    """Latest version of every usable section, by Act."""
    by_act: dict[str, list[SectionVersion]] = defaultdict(list)
    for (act_id, _), versions in sorted(store._versions.items()):
        v = max(versions, key=lambda x: x.valid_from)
        if len(v.text) < 80 or not v.title or _SKIP_TITLE.search(v.title) or _SKIP_TITLE.search(v.text[:60]):
            continue
        by_act[act_id].append(v)
    return by_act


def _distractor_pool(rng: random.Random, v: SectionVersion, same_act: list[SectionVersion],
                     chapter: dict[tuple[str, str], str]) -> list[SectionVersion]:
    """Same-chapter sections first, then the rest of the Act, all with a different heading."""
    title = _clean_title(v.title).lower()
    others = [o for o in same_act if o.section != v.section and _clean_title(o.title).lower() != title]
    ch = chapter.get((v.act, v.section))
    near = [o for o in others if ch and chapter.get((o.act, o.section)) == ch]
    far = [o for o in others if o not in near]
    rng.shuffle(near)
    rng.shuffle(far)
    return (near + far)[:12]


def section_mcqs(store: StatuteStore, chapters: dict[tuple[str, str], str] | None = None,
                 acts: set[str] | None = None) -> list[ChatExample]:
    """``title`` and ``subject`` questions for every Act in force today."""
    chapters = chapters or {}
    out: list[ChatExample] = []
    for act_id, secs in _current(store).items():
        act = store.acts.get(act_id)
        if act is None or act.repealed or (acts and act_id not in acts):
            continue
        name = f"{act.name}, {act.year}"
        unit = _unit(act_id)
        title_count = defaultdict(int)
        for v in secs:
            title_count[_clean_title(v.title).lower()] += 1
        for v in secs:
            title = _clean_title(v.title)
            why = (f"{unit} {v.section} of the {name} is headed “{title}”. It provides: "
                   f"“{_excerpt(v.text)}”")
            lic = v.source.license if v.source else ""
            # which section deals with <title>: only when the heading is unique in the Act
            if title_count[title.lower()] == 1:
                eid = f"mcq:title:{act_id}:{v.section}"
                rng = _rng(eid)
                pool = [f"{unit} {o.section}" for o in _distractor_pool(rng, v, secs, chapters)]
                got = _options(rng, f"{unit} {v.section}", pool)
                if got:
                    q = f"Which provision of the {name} deals with “{title}”?"
                    ex = exam_example(eid, q, got[0], got[1], why, source="india_code")
                    if ex:
                        out.append(ex.model_copy(update={"license": lic, "group": f"sec:{act_id}:{v.section}"}))
            # what does <section> deal with
            eid = f"mcq:subject:{act_id}:{v.section}"
            rng = _rng(eid)
            pool = [_clean_title(o.title) for o in _distractor_pool(rng, v, secs, chapters)]
            got = _options(rng, title, pool)
            if got:
                q = f"{unit} {v.section} of the {name} deals with:"
                ex = exam_example(eid, q, got[0], got[1], why, source="india_code")
                if ex:
                    out.append(ex.model_copy(update={"license": lic, "group": f"sec:{act_id}:{v.section}"}))
    return out


def _title_of(store: StatuteStore, act: str, section: str) -> str:
    versions = store._versions.get((act, section.split("(")[0])) or []
    return _clean_title(max(versions, key=lambda x: x.valid_from).title) if versions else ""


def mapping_mcqs(table: CorrespondenceTable, store: StatuteStore) -> list[ChatExample]:
    """``fwd`` and ``rev`` questions from verified one-to-one rows of the official table.

    An old section that the table maps to several new ones (or the reverse) is
    left out: a single-answer question would be wrong for it.
    """
    linked = [m for m in table.rows if m.verified and m.old_section and m.new_section]
    rows = [m for m in linked if m.relation in (Relation.EQUIVALENT, Relation.MODIFIED)]
    fwd, rev = defaultdict(list), defaultdict(list)
    for m in linked:
        fwd[(m.old_act, m.old_section)].append(m)
        rev[(m.new_act, m.new_section)].append(m)
    new_pool, old_pool = defaultdict(list), defaultdict(list)
    for m in rows:
        new_pool[m.new_act].append(m.new_section)
        old_pool[m.old_act].append(m.old_section)
    acts = store.acts
    out: list[ChatExample] = []
    for m in rows:
        if len(fwd[(m.old_act, m.old_section)]) != 1 or len(rev[(m.new_act, m.new_section)]) != 1:
            continue
        old_a, new_a = acts.get(m.old_act), acts.get(m.new_act)
        if old_a is None or new_a is None:
            continue
        old_name, new_name = f"{old_a.name}, {old_a.year}", f"{new_a.name}, {new_a.year}"
        old_t, new_t = _title_of(store, m.old_act, m.old_section), _title_of(store, m.new_act, m.new_section)
        old_desc = f"section {m.old_section} of the {old_name}" + (f" (“{old_t}”)" if old_t else "")
        new_desc = f"section {m.new_section} of the {new_name}" + (f" (“{new_t}”)" if new_t else "")
        change = ("The provision is carried over with renumbering only." if m.relation == Relation.EQUIVALENT
                  else f"The provision is modified: {m.note.rstrip('.')}.")
        why = (f"Under the official BPR&D correspondence table, {old_desc} corresponds to {new_desc}. "
               f"{change} The {new_a.id} applies from {NEW_CODE_START}. "
               + SAVINGS.get(m.old_act, ""))
        for kind in ("fwd", "rev"):
            eid = f"mcq:{kind}:{m.old_act}:{m.old_section}:{m.new_act}:{m.new_section}"
            rng = _rng(eid)
            if kind == "fwd":
                q = f"Section {m.old_section} of the {old_name}" + (f" (“{old_t}”)" if old_t else "") + \
                    f" corresponds to which section of the {new_name}?"
                got = _options(rng, f"Section {m.new_section}",
                               _near(f"Section {m.new_section}", [f"Section {s}" for s in new_pool[m.new_act]]))
            else:
                q = f"Section {m.new_section} of the {new_name}" + (f" (“{new_t}”)" if new_t else "") + \
                    f" replaces which section of the {old_name}?"
                got = _options(rng, f"Section {m.old_section}",
                               _near(f"Section {m.old_section}", [f"Section {s}" for s in old_pool[m.old_act]]))
            if not got:
                continue
            ex = exam_example(eid, q, got[0], got[1], why, source="bprd_correspondence")
            if ex:
                out.append(ex.model_copy(update={
                    "group": f"map:{m.old_act}:{m.old_section}",
                    "license": "Government of India publication (BPR&D, MHA); statute references are facts"}))
    return out


def build(store: StatuteStore, table: CorrespondenceTable | None,
          chapters: dict[tuple[str, str], str] | None = None) -> list[ChatExample]:
    out = section_mcqs(store, chapters)
    if table is not None:
        out += mapping_mcqs(table, store)
    return out
