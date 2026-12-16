"""Builds the memory block that goes into every prompt for a matter.

The block is short and fixed in shape, so it sits at the start of the prompt
and the server's prefix cache can reuse it across turns.
"""
from __future__ import annotations

from illa.law.date_rules import choose_codes
from illa.matter.store import MatterStore
from datetime import date


def memory_block(store: MatterStore, matter_id: str, max_hearings: int = 6, max_notes: int = 8) -> str:
    m = store.get_matter(matter_id)
    lines = [f"MATTER: {m['title']}", f"Court: {m['court'] or 'not recorded'}", f"We act for: the {m['side']}"]
    if m.get("practice_area"):
        lines.append(f"Practice area: {m['practice_area']}")
    for k, v in m["profile"].items():
        lines.append(f"{k.replace('_', ' ').capitalize()}: {v}")
    if m.get("offence_date"):
        started = date.fromisoformat(m["proceeding_started"]) if m.get("proceeding_started") else None
        c = choose_codes(date.fromisoformat(m["offence_date"]), started)
        lines.append(f"Applicable codes: {c.substantive} (offence dated {m['offence_date']}), {c.procedure}, {c.evidence}")
        for r in c.needs_review:
            lines.append(f"  Check: {r}")
    hearings = store.hearings(matter_id)[-max_hearings:]
    if hearings:
        lines.append("HEARINGS (oldest first):")
        for h in hearings:
            bits = [h.get("order_date") or "undated"]
            if h.get("status"):
                bits.append(str(h["status"]))
            if h.get("directions"):
                bits.append("; ".join(h["directions"]))
            if h.get("next_date"):
                bits.append(f"next on {h['next_date']}" + (f" for {h['purpose_of_next_date']}" if h.get("purpose_of_next_date") else ""))
            lines.append("- " + " | ".join(bits))
    notes = store.notes(matter_id)[-max_notes:]
    if notes:
        lines.append("NOTES:")
        lines += [f"- {n['text']}" for n in notes]
    docs = store.documents(matter_id)
    if docs:
        lines.append("DOCUMENTS: " + "; ".join(f"{d['name']} ({d['pages']} pages)" for d in docs))
    return "\n".join(lines)
