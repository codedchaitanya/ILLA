"""Interactive argument building for a matter.

Flow:
1. The lawyer names the issue. ILLA drafts submissions for the lawyer's side,
   grounded in passages retrieved from the case file.
2. ILLA asks whether to draft the other side's likely arguments or take them
   from the lawyer. Drafting the opponent is optional.
3. Either way, ILLA then drafts the reply to those arguments.

Every draft cites case-file passages as ``[cite:ID]`` and is run through the
citation verifier before it is shown. Findings travel with the draft so the UI
can mark anything unverified.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date

from illa.citations.verifier import CaseIndex, SupportChecker, VerificationReport, verify
from illa.law.correspondence import CorrespondenceTable
from illa.citations.parser import parse_statutes
from illa.law.store import StatuteStore
from illa.matter.memory import memory_block
from illa.matter.store import MatterStore
from illa.serving.client import LLMClient
from illa.training.prompts import ARGUMENTS

OPPOSITE = {"prosecution": "defence", "defence": "prosecution", "petitioner": "respondent",
            "respondent": "petitioner", "appellant": "respondent", "plaintiff": "defendant", "defendant": "plaintiff"}
ASK_OPPONENT = ("Shall I draft the other side's likely arguments, or would you rather give me their arguments "
                "yourself? Reply 'draft' or paste their arguments. Reply 'skip' to stop here.")
_DRAFT = re.compile(r"(?i)^\s*(?:draft|yes|you draft|generate|go ahead|please draft)\b")
_SKIP = re.compile(r"(?i)^\s*(?:skip|no|stop|not now|none)\b")


@dataclass
class Draft:
    kind: str  # "own" | "opponent" | "rebuttal"
    side: str
    text: str
    passages: dict[str, dict]  # cited-able passages: id -> {page, doc_id, text}
    findings: list[dict] = field(default_factory=list)
    code_notes: list[str] = field(default_factory=list)
    ok: bool = True


@dataclass
class Turn:
    stage: str
    drafts: list[Draft]
    question: str | None = None

    def to_dict(self) -> dict:
        return {"stage": self.stage, "question": self.question, "drafts": [asdict(d) for d in self.drafts]}


class ArgumentSession:
    def __init__(self, store: MatterStore, llm: LLMClient, statutes: StatuteStore | None = None,
                 case_index: CaseIndex | None = None, support_checker: SupportChecker | None = None,
                 mapping: CorrespondenceTable | None = None, k: int = 8):
        self.store, self.llm, self.statutes = store, llm, statutes
        self.case_index, self.support_checker, self.mapping, self.k = case_index, support_checker, mapping, k

    # ---- public --------------------------------------------------------
    def start(self, matter_id: str, issue: str) -> Turn:
        m = self.store.get_matter(matter_id)
        self.store.add_message(matter_id, "user", issue, {"flow": "arguments"})
        own = self._draft(matter_id, "own", m["side"], issue,
                          f"Issue: {issue}\n\nDraft the submissions for the {m['side']}.")
        self.store.set_state(matter_id, {"flow": "arguments", "stage": "awaiting_opponent_choice", "issue": issue,
                                         "own": own.text})
        self.store.add_message(matter_id, "assistant", own.text, {"kind": "own", "ok": own.ok, "draft": asdict(own),
                                                                    "question": ASK_OPPONENT})
        return Turn("awaiting_opponent_choice", [own], ASK_OPPONENT)

    def reply(self, matter_id: str, text: str) -> Turn:
        m = self.store.get_matter(matter_id)
        st = m["state"]
        if st.get("flow") != "arguments" or st.get("stage") not in {"awaiting_opponent_choice", "awaiting_opponent_text"}:
            raise ValueError("no argument session is waiting for a reply on this matter")
        self.store.add_message(matter_id, "user", text, {"flow": "arguments"})
        other = OPPOSITE[m["side"]]
        if _SKIP.match(text) and len(text) < 40:
            self.store.set_state(matter_id, {**st, "stage": "done"})
            return Turn("done", [])
        drafts: list[Draft] = []
        if _DRAFT.match(text) and len(text) < 40:
            opp = self._draft(matter_id, "opponent", other, st["issue"],
                              f"Issue: {st['issue']}\n\nDraft the strongest submissions for the {other}, "
                              f"as their counsel would put them.")
            drafts.append(opp)
            opponent_text, source = opp.text, "drafted"
        else:
            opponent_text, source = text.strip(), "provided"
        reb = self._draft(matter_id, "rebuttal", m["side"], st["issue"] + " " + opponent_text[:600],
                          f"Issue: {st['issue']}\n\nOur submissions so far:\n{st['own']}\n\n"
                          f"The {other} submits:\n{opponent_text}\n\nDraft the reply for the {m['side']}, "
                          f"answering each of their points in turn.")
        drafts.append(reb)
        self.store.set_state(matter_id, {**st, "stage": "done", "opponent": opponent_text, "opponent_source": source,
                                         "rebuttal": reb.text})
        self.store.add_note(matter_id, f"Arguments on '{st['issue']}': opponent's case was {source}; reply drafted.")
        for d in drafts:
            self.store.add_message(matter_id, "assistant", d.text, {"kind": d.kind, "ok": d.ok, "draft": asdict(d)})
        return Turn("done", drafts)

    # ---- internals -----------------------------------------------------
    def _draft(self, matter_id: str, kind: str, side: str, query: str, instruction: str) -> Draft:
        m = self.store.get_matter(matter_id)
        hits = self.store.index(matter_id).search(query, k=self.k)
        passages = {h.paragraph.id: {"page": h.paragraph.page, "doc_id": h.paragraph.doc_id, "text": h.paragraph.text}
                    for h in hits}
        context = "\n".join(f"[{pid}] (page {p['page']}) {p['text']}" for pid, p in passages.items())
        messages = [
            {"role": "system", "content": ARGUMENTS},
            {"role": "user", "content": f"{memory_block(self.store, matter_id)}\n\nCASE FILE PASSAGES:\n"
                                        f"{context or '(no passages found)'}\n\n{instruction}\n"
                                        "Cite case-file facts as [cite:ID] using only the IDs above."},
        ]
        text = self.llm.complete(messages, adapter="arguments", max_tokens=1500).text
        offence = date.fromisoformat(m["offence_date"]) if m.get("offence_date") else None
        started = date.fromisoformat(m["proceeding_started"]) if m.get("proceeding_started") else None
        report: VerificationReport = verify(text, {pid: p["text"] for pid, p in passages.items()}, self.statutes,
                                            offence, started, self.case_index, self.support_checker)
        notes = []
        if self.mapping is not None:
            for c in parse_statutes(text):
                if c.act.upper() in {"IPC", "CRPC", "IEA"}:
                    note = self.mapping.display(c.act, c.section.split("(")[0])
                    if note not in notes:
                        notes.append(note)
        return Draft(kind=kind, side=side, text=text, passages=passages,
                     findings=[{"kind": f.kind, "target": f.target, "status": f.status.value, "detail": f.detail}
                               for f in report.findings],
                     code_notes=notes, ok=report.ok)
