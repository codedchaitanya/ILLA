"""ILLA HTTP API.

  POST /matters                                create a matter (title, side, court, dates)
  GET  /matters, GET /matters/{id}             list / open a matter with its memory
  POST /matters/{id}/documents                 upload a case-file PDF or text file (indexed at once, summarised in background)
  GET  /matters/{id}/documents/{doc}/tree      page tree with paragraph IDs
  GET  /matters/{id}/search?q=                 hybrid search over the case file
  POST /matters/{id}/arguments                 start the argument chat on an issue
  POST /matters/{id}/arguments/reply           'draft', 'skip', or the opponent's arguments
  POST /matters/{id}/hearings                  log a hearing from an order's text
  GET  /matters/{id}/hearings                  hearing log
  POST /matters/{id}/notes                     save a decision or note to memory

Run: ILLA_LLM_URL=http://gpu-host:8000/v1 ILLA_BASE_MODEL=<served name> uvicorn illa.api.app:app
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi.responses import FileResponse
from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from illa.chat.arguments import ArgumentSession
from illa.chat.hearing import log_hearing
from illa.ingest.pipeline import ingest_file, summarise_document
from illa.law.correspondence import CorrespondenceTable
from illa.law.store import StatuteStore
from illa.matter.memory import memory_block
from illa.matter.store import MatterStore
from illa.retrieval.index import page_tree
from illa.serving.client import LLMClient, OpenAICompatClient
from illa.serving.demo import DemoLLM

LAW_DIR = Path(__file__).resolve().parents[2] / "data" / "law"
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


class MatterIn(BaseModel):
    title: str
    side: str
    court: str = ""
    practice_area: str | None = None
    offence_date: str | None = None
    proceeding_started: str | None = None


class IssueIn(BaseModel):
    issue: str


class TextIn(BaseModel):
    text: str


def create_app(store: MatterStore | None = None, llm: LLMClient | None = None, api_key: str | None = None) -> FastAPI:
    app = FastAPI(title="ILLA", version="0.2.0")
    store = store or MatterStore(os.environ.get("ILLA_DB", "illa.db"))
    api_key = api_key if api_key is not None else os.environ.get("ILLA_API_KEY")
    statutes = StatuteStore.from_dir(LAW_DIR)
    demo = llm is None and not os.environ.get("ILLA_LLM_URL") and os.environ.get("ILLA_DEMO") == "1"
    table_path = LAW_DIR / "correspondence.csv"
    mapping = CorrespondenceTable.load(table_path if table_path.exists() else LAW_DIR / "correspondence_seed.csv")

    def get_llm() -> LLMClient:
        nonlocal llm
        if llm is None:
            url = os.environ.get("ILLA_LLM_URL")
            if not url and demo:
                llm = DemoLLM()
                return llm
            if not url:
                raise HTTPException(503, "No model server configured (set ILLA_LLM_URL, or ILLA_DEMO=1 for demo mode).")
            llm = OpenAICompatClient(url, os.environ.get("ILLA_BASE_MODEL", "illa-litigation"),
                                     os.environ.get("ILLA_LLM_KEY", "EMPTY"))
        return llm

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and x_api_key != api_key:
            raise HTTPException(401, "invalid API key")

    def matter(matter_id: str) -> dict:
        try:
            return store.get_matter(matter_id)
        except KeyError:
            raise HTTPException(404, "matter not found")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/config")
    def config() -> dict:
        """What the web page needs before sign-in: whether a key is required and which model mode is active."""
        mode = "demo" if demo else ("model" if (llm is not None or os.environ.get("ILLA_LLM_URL")) else "none")
        return {"auth_required": bool(api_key), "model_mode": mode}

    @app.get("/matters/{matter_id}/paragraphs/{paragraph_id}", dependencies=[Depends(auth)])
    def paragraph(matter_id: str, paragraph_id: str) -> dict:
        matter(matter_id)
        row = store.db.execute("SELECT p.*, d.name AS doc_name FROM paragraphs p JOIN documents d ON d.id=p.doc_id "
                               "WHERE p.matter_id=? AND p.id=?", (matter_id, paragraph_id)).fetchone()
        if row is None:
            raise HTTPException(404, "passage not found")
        return {"id": row["id"], "doc_id": row["doc_id"], "doc_name": row["doc_name"], "page": row["page"],
                "text": row["text"]}

    @app.post("/matters", dependencies=[Depends(auth)])
    def create_matter(body: MatterIn) -> dict:
        try:
            return store.create_matter(**body.model_dump())
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/matters", dependencies=[Depends(auth)])
    def list_matters() -> list[dict]:
        return store.list_matters()

    @app.get("/matters/{matter_id}", dependencies=[Depends(auth)])
    def open_matter(matter_id: str) -> dict:
        m = matter(matter_id)
        return {**m, "memory": memory_block(store, matter_id), "documents": store.documents(matter_id),
                "hearings": store.hearings(matter_id), "messages": store.messages(matter_id)}

    @app.post("/matters/{matter_id}/documents", dependencies=[Depends(auth)])
    async def upload(matter_id: str, background: BackgroundTasks, file: UploadFile = File(...)) -> dict:
        matter(matter_id)
        suffix = Path(file.filename or "upload.txt").suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise HTTPException(415, "upload a PDF or a text file")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(await file.read())
            info = ingest_file(store, matter_id, path)
        store.db.execute("UPDATE documents SET name=? WHERE id=?", (file.filename, info["doc_id"]))
        store.db.commit()
        if not info["needs_ocr"] and (llm is not None or demo or os.environ.get("ILLA_LLM_URL")):
            background.add_task(summarise_document, store, get_llm(), matter_id, info["doc_id"])
        return info

    @app.get("/matters/{matter_id}/documents/{doc_id}/tree", dependencies=[Depends(auth)])
    def tree(matter_id: str, doc_id: str) -> dict:
        matter(matter_id)
        return page_tree(store.paragraphs(matter_id, doc_id))

    @app.get("/matters/{matter_id}/search", dependencies=[Depends(auth)])
    def search(matter_id: str, q: str, k: int = 8) -> list[dict]:
        matter(matter_id)
        return [{"id": h.paragraph.id, "page": h.paragraph.page, "doc_id": h.paragraph.doc_id,
                 "text": h.paragraph.text, "score": h.score} for h in store.index(matter_id).search(q, k=k)]

    def session() -> ArgumentSession:
        return ArgumentSession(store, get_llm(), statutes=statutes, mapping=mapping)

    @app.post("/matters/{matter_id}/arguments", dependencies=[Depends(auth)])
    def start_arguments(matter_id: str, body: IssueIn) -> dict:
        matter(matter_id)
        return session().start(matter_id, body.issue).to_dict()

    @app.post("/matters/{matter_id}/arguments/reply", dependencies=[Depends(auth)])
    def reply_arguments(matter_id: str, body: TextIn) -> dict:
        matter(matter_id)
        try:
            return session().reply(matter_id, body.text).to_dict()
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/matters/{matter_id}/hearings", dependencies=[Depends(auth)])
    def add_hearing(matter_id: str, body: TextIn) -> dict:
        matter(matter_id)
        return log_hearing(store, get_llm(), matter_id, body.text)

    @app.get("/matters/{matter_id}/hearings", dependencies=[Depends(auth)])
    def hearings(matter_id: str) -> list[dict]:
        matter(matter_id)
        return store.hearings(matter_id)

    @app.post("/matters/{matter_id}/notes", dependencies=[Depends(auth)])
    def add_note(matter_id: str, body: TextIn) -> dict:
        matter(matter_id)
        return {"id": store.add_note(matter_id, body.text)}

    return app


def __getattr__(name: str):  # lazy module-level ``app`` for ``uvicorn illa.api.app:app``
    if name == "app":
        return create_app()
    raise AttributeError(name)
