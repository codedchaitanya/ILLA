"""Matter workspace storage (SQLite).

A matter holds the case file (documents and their paragraphs), the hearing
log, the chat, and three layers of memory:

* ``profile``  facts that hold for the whole matter (parties, court, charges, our side, key dates)
* ``hearing``  one entry per hearing, newest last (kept in the hearings table)
* ``notes``    short summaries of past chat sessions and decisions the lawyer made

SQLite keeps the prototype to one file; the same schema moves to Postgres later.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from illa.retrieval.index import HybridIndex, Paragraph

SCHEMA = """
CREATE TABLE IF NOT EXISTS matters (id TEXT PRIMARY KEY, title TEXT, court TEXT, side TEXT, practice_area TEXT,
  offence_date TEXT, proceeding_started TEXT, profile TEXT DEFAULT '{}', state TEXT DEFAULT '{}', created_at TEXT);
CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, matter_id TEXT, name TEXT, kind TEXT, pages INTEGER,
  needs_ocr INTEGER, redacted INTEGER, summary TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS paragraphs (id TEXT PRIMARY KEY, matter_id TEXT, doc_id TEXT, page INTEGER, text TEXT);
CREATE TABLE IF NOT EXISTS hearings (id TEXT PRIMARY KEY, matter_id TEXT, order_date TEXT, next_date TEXT,
  data TEXT, source_doc TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS notes (id TEXT PRIMARY KEY, matter_id TEXT, kind TEXT, text TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, matter_id TEXT, role TEXT, content TEXT, meta TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_par_matter ON paragraphs(matter_id);
CREATE INDEX IF NOT EXISTS idx_msg_matter ON messages(matter_id, created_at);
"""

SIDES = {"prosecution", "defence", "petitioner", "respondent", "appellant", "plaintiff", "defendant"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class MatterStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._indexes: dict[str, HybridIndex] = {}

    # ---- matters -------------------------------------------------------
    def create_matter(self, title: str, side: str, court: str = "", practice_area: str | None = None,
                      offence_date: str | None = None, proceeding_started: str | None = None) -> dict:
        if side not in SIDES:
            raise ValueError(f"side must be one of {sorted(SIDES)}")
        mid = _id("m")
        self.db.execute("INSERT INTO matters (id,title,court,side,practice_area,offence_date,proceeding_started,created_at)"
                        " VALUES (?,?,?,?,?,?,?,?)",
                        (mid, title, court, side, practice_area, offence_date, proceeding_started, _now()))
        self.db.commit()
        return self.get_matter(mid)

    def get_matter(self, matter_id: str) -> dict:
        row = self.db.execute("SELECT * FROM matters WHERE id=?", (matter_id,)).fetchone()
        if row is None:
            raise KeyError(matter_id)
        d = dict(row)
        d["profile"], d["state"] = json.loads(d["profile"]), json.loads(d["state"])
        return d

    def list_matters(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT id,title,court,side,practice_area,created_at FROM matters "
                                                 "ORDER BY created_at DESC")]

    def update_profile(self, matter_id: str, **facts) -> dict:
        profile = self.get_matter(matter_id)["profile"]
        profile.update({k: v for k, v in facts.items() if v is not None})
        self.db.execute("UPDATE matters SET profile=? WHERE id=?", (json.dumps(profile), matter_id))
        self.db.commit()
        return profile

    def set_state(self, matter_id: str, state: dict) -> None:
        self.db.execute("UPDATE matters SET state=? WHERE id=?", (json.dumps(state), matter_id))
        self.db.commit()

    # ---- documents and paragraphs --------------------------------------
    def add_document(self, matter_id: str, name: str, paragraphs: list[Paragraph], pages: int, kind: str = "case_file",
                     needs_ocr: bool = False, redacted: bool = False, doc_id: str | None = None) -> str:
        self.get_matter(matter_id)
        doc_id = doc_id or _id("d")
        self.db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (doc_id, matter_id, name, kind, pages, int(needs_ocr), int(redacted), None, "indexed", _now()))
        self.db.executemany("INSERT INTO paragraphs VALUES (?,?,?,?,?)",
                            [(p.id, matter_id, doc_id, p.page, p.text) for p in paragraphs])
        self.db.commit()
        self._indexes.pop(matter_id, None)
        return doc_id

    def set_summary(self, doc_id: str, summary: str) -> None:
        self.db.execute("UPDATE documents SET summary=?, status='summarised' WHERE id=?", (summary, doc_id))
        self.db.commit()

    def documents(self, matter_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM documents WHERE matter_id=? ORDER BY created_at",
                                                 (matter_id,))]

    def paragraphs(self, matter_id: str, doc_id: str | None = None) -> list[Paragraph]:
        q, args = "SELECT * FROM paragraphs WHERE matter_id=?", [matter_id]
        if doc_id:
            q, args = q + " AND doc_id=?", args + [doc_id]
        return [Paragraph(id=r["id"], doc_id=r["doc_id"], page=r["page"], text=r["text"])
                for r in self.db.execute(q + " ORDER BY doc_id, page, rowid", args)]

    def index(self, matter_id: str) -> HybridIndex:
        if matter_id not in self._indexes:
            ix = HybridIndex()
            ix.add(self.paragraphs(matter_id))
            self._indexes[matter_id] = ix
        return self._indexes[matter_id]

    # ---- hearings, notes, chat -----------------------------------------
    def add_hearing(self, matter_id: str, data: dict, source_doc: str | None = None) -> dict:
        hid = _id("h")
        self.db.execute("INSERT INTO hearings VALUES (?,?,?,?,?,?,?)",
                        (hid, matter_id, data.get("order_date"), data.get("next_date"), json.dumps(data), source_doc, _now()))
        self.db.commit()
        return {"id": hid, **data}

    def hearings(self, matter_id: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM hearings WHERE matter_id=? ORDER BY COALESCE(order_date, created_at), created_at",
                               (matter_id,))
        return [{"id": r["id"], "source_doc": r["source_doc"], **json.loads(r["data"])} for r in rows]

    def add_note(self, matter_id: str, text: str, kind: str = "decision") -> str:
        nid = _id("n")
        self.db.execute("INSERT INTO notes VALUES (?,?,?,?,?)", (nid, matter_id, kind, text, _now()))
        self.db.commit()
        return nid

    def notes(self, matter_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM notes WHERE matter_id=? ORDER BY created_at, rowid", (matter_id,))]

    def add_message(self, matter_id: str, role: str, content: str, meta: dict | None = None) -> str:
        mid = _id("msg")
        self.db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?)",
                        (mid, matter_id, role, content, json.dumps(meta or {}), _now()))
        self.db.commit()
        return mid

    def messages(self, matter_id: str, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT * FROM (SELECT *, rowid AS r FROM messages WHERE matter_id=? ORDER BY r DESC LIMIT ?) "
                               "ORDER BY r", (matter_id, limit)).fetchall()
        return [{"id": r["id"], "role": r["role"], "content": r["content"], "meta": json.loads(r["meta"]),
                 "created_at": r["created_at"]} for r in rows]
