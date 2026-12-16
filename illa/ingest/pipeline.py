"""Case-file ingestion: text → redaction → paragraphs → index, then a background summary.

Typed PDFs are read directly. Pages with almost no text are flagged for OCR
(``illa/ingest/ocr.py``, GPU). The summary is a map-reduce over the document
with paragraph IDs kept, so every line of the summary links back to a page.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from illa.matter.store import MatterStore
from illa.redaction.victim import redact
from illa.retrieval.index import Paragraph, split_paragraphs
from illa.serving.client import LLMClient
from illa.training.prompts import LITIGATION

OcrFn = Callable[[Path], list[str]]


def read_pdf_pages(path: Path) -> list[str]:
    import fitz  # PyMuPDF

    with fitz.open(path) as doc:
        return [page.get_text() for page in doc]


def ingest_pages(store: MatterStore, matter_id: str, name: str, pages: list[str], kind: str = "case_file",
                 victim_names: list[str] | None = None) -> dict:
    joined = "\n\n".join(pages)
    needs_ocr = len(joined.strip()) < 200 * max(len(pages), 1) * 0.25
    res = redact(joined, extra_names=victim_names or [])
    if res.applies and (res.replacements or victim_names):
        pages = [redact(p, extra_names=res.names, force=True).text for p in pages]
    doc_id = store.add_document(matter_id, name, [], len(pages), kind, needs_ocr, res.applies and bool(res.names))
    paragraphs = split_paragraphs(doc_id, pages)
    store.db.executemany("INSERT INTO paragraphs VALUES (?,?,?,?,?)",
                         [(p.id, matter_id, doc_id, p.page, p.text) for p in paragraphs])
    store.db.commit()
    store._indexes.pop(matter_id, None)
    return {"doc_id": doc_id, "pages": len(pages), "paragraphs": len(paragraphs), "needs_ocr": needs_ocr,
            "redacted_names": len(res.names) if res.applies else 0}


def ingest_file(store: MatterStore, matter_id: str, path: Path, ocr: OcrFn | None = None, **kw) -> dict:
    pages = read_pdf_pages(path) if path.suffix.lower() == ".pdf" else [path.read_text(encoding="utf-8", errors="ignore")]
    if ocr and sum(len(p.strip()) for p in pages) < 50 * max(len(pages), 1):
        pages = ocr(path)
    return ingest_pages(store, matter_id, path.name, pages, **kw)


def _batches(paragraphs: list[Paragraph], max_chars: int) -> list[list[Paragraph]]:
    out, cur, size = [], [], 0
    for p in paragraphs:
        if cur and size + len(p.text) > max_chars:
            out.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p.text)
    if cur:
        out.append(cur)
    return out


def summarise_document(store: MatterStore, llm: LLMClient, matter_id: str, doc_id: str, max_chars: int = 16000) -> str:
    """Map-reduce summary. Runs as a background job after upload."""
    paragraphs = store.paragraphs(matter_id, doc_id)
    partials = []
    for batch in _batches(paragraphs, max_chars):
        text = "\n".join(f"[{p.id}] {p.text}" for p in batch)
        partials.append(llm.complete([
            {"role": "system", "content": LITIGATION},
            {"role": "user", "content": "Summarise this part of a case file as short points. End each point with the "
                                        "passage it comes from, as [cite:ID]. Use only what is written here.\n\n" + text},
        ], adapter="litigation", max_tokens=700).text)
    if len(partials) == 1:
        summary = partials[0]
    else:
        summary = llm.complete([
            {"role": "system", "content": LITIGATION},
            {"role": "user", "content": "Merge these partial summaries of one case file into a single summary with the "
                                        "headings Parties, Facts, Charges or claims, Procedural history, Key evidence. "
                                        "Keep every [cite:ID] marker.\n\n" + "\n\n".join(partials)},
        ], adapter="litigation", max_tokens=1200).text
    store.set_summary(doc_id, summary)
    return summary
