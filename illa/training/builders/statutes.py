"""Training examples from the statute store and the correspondence table.

Only complete provision text is used as an answer (never a bare title), and
only correspondence rows marked ``verified`` are used, so an unchecked mapping
cannot be trained in.
"""
from __future__ import annotations

from illa.law.correspondence import CorrespondenceTable, Relation
from illa.law.store import StatuteStore
from illa.training.prompts import SYSTEM_FOR_TASK
from illa.training.schema import ChatExample, Message


def _ex(eid: str, task: str, user: str, answer: str, source: str, license_: str = "") -> ChatExample:
    return ChatExample(id=eid, task=task, group=eid.rsplit(":", 1)[0], source=source, license=license_,
                       messages=[Message(role="system", content=SYSTEM_FOR_TASK[task]),
                                 Message(role="user", content=user),
                                 Message(role="assistant", content=answer)])


def statute_examples(store: StatuteStore, min_text_chars: int = 80) -> list[ChatExample]:
    out = []
    for (act_id, section), versions in sorted(store._versions.items()):
        act = store.acts.get(act_id)
        act_name = f"{act.name}, {act.year}" if act else act_id
        for v in versions:
            if len(v.text) < min_text_chars:
                continue
            until = f" until {v.valid_to.isoformat()}" if v.valid_to else ""
            answer = (f"Section {section} of the {act_name} ({v.title}), as in force from "
                      f"{v.valid_from.isoformat()}{until}, provides:\n\n{v.text}")
            src = v.source.source if v.source else ""
            lic = v.source.license if v.source else ""
            out.append(_ex(f"statute:{act_id}:{section}:{v.valid_from.isoformat()}", "statute_qa",
                           f"What does section {section} of the {act_name} provide, as on {v.valid_from.isoformat()}?",
                           answer, src, lic))
    return out


def mapping_examples(table: CorrespondenceTable, include_unverified: bool = False) -> list[ChatExample]:
    out = []
    for m in table.rows:
        if not (m.verified or include_unverified) or not m.old_section:
            continue
        if m.relation == Relation.NO_EQUIVALENT or not m.new_section:
            answer = (f"{m.old_act} section {m.old_section} has no direct equivalent in the "
                      f"{m.new_act or 'new code'}." + (f" Note: {m.note}." if m.note else ""))
        else:
            changed = "" if m.relation == Relation.EQUIVALENT else f" The provision is {m.relation.value}: {m.note}."
            answer = (f"{m.old_act} section {m.old_section} corresponds to {m.new_act} section {m.new_section}."
                      f"{changed} For an offence before 1 July 2024 the {m.old_act} provision still applies.")
        out.append(_ex(f"map:{m.old_act}:{m.old_section}:fwd", "code_mapping",
                       f"Which provision of the new code corresponds to section {m.old_section} of the {m.old_act}?",
                       answer, "manual"))
    return out
