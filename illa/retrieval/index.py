"""Case-file index: paragraphs with stable IDs, a page tree and hybrid search.

Every paragraph gets an ID ``<doc>:p<page>:<n>``. The same IDs are used by the
page tree (for browsing), by search (for retrieval) and by ``[cite:ID]`` markers
in generated text, so a citation always resolves to an exact passage and page.

Search is BM25, optionally fused with an embedding search (reciprocal rank
fusion) and reranked. The embedder and reranker are plug-ins so the index runs
without a GPU.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Sequence

Embedder = Callable[[list[str]], list[list[float]]]
Reranker = Callable[[str, list[str]], list[float]]
_TOKEN = re.compile(r"[a-z0-9]+(?:\([a-z0-9]+\))*")


@dataclass
class Paragraph:
    id: str
    doc_id: str
    page: int
    text: str
    heading: str | None = None


@dataclass
class Hit:
    paragraph: Paragraph
    score: float


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def split_paragraphs(doc_id: str, pages: Sequence[str], max_chars: int = 1800) -> list[Paragraph]:
    """Split page texts into paragraphs, keeping page numbers. Long blocks are cut at sentence ends."""
    out: list[Paragraph] = []
    for pno, page in enumerate(pages, 1):
        blocks = [b.strip() for b in re.split(r"(?m)\n\s*\n|^(?=\s*\d{1,3}\.\s+\S)", page) if b and b.strip()]
        n = 0
        for block in blocks:
            block = re.sub(r"\s*\n\s*", " ", block)
            while block:
                piece = block
                if len(block) > max_chars:
                    cut = block.rfind(". ", 0, max_chars)
                    cut = cut + 1 if cut > max_chars // 3 else max_chars
                    piece = block[:cut]
                block = block[len(piece):].strip()
                if len(piece.strip()) < 20:
                    continue
                n += 1
                out.append(Paragraph(id=f"{doc_id}:p{pno}:{n}", doc_id=doc_id, page=pno, text=piece.strip()))
    return out


def page_tree(paragraphs: Sequence[Paragraph]) -> dict:
    """document -> pages -> paragraph ids, with the full text on each leaf."""
    docs: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for p in paragraphs:
        docs[p.doc_id][p.page].append({"id": p.id, "text": p.text})
    return {d: [{"page": pg, "paragraphs": items} for pg, items in sorted(pages.items())] for d, pages in docs.items()}


@dataclass
class HybridIndex:
    k1: float = 1.5
    b: float = 0.75
    embedder: Embedder | None = None
    reranker: Reranker | None = None
    paragraphs: list[Paragraph] = field(default_factory=list)
    _tf: list[Counter] = field(default_factory=list)
    _df: Counter = field(default_factory=Counter)
    _len: list[int] = field(default_factory=list)
    _vecs: list[list[float]] = field(default_factory=list)

    def add(self, paragraphs: Sequence[Paragraph]) -> None:
        for p in paragraphs:
            toks = tokenize(p.text)
            tf = Counter(toks)
            self.paragraphs.append(p)
            self._tf.append(tf)
            self._len.append(len(toks))
            self._df.update(tf.keys())
        if self.embedder and paragraphs:
            self._vecs.extend(self.embedder([p.text for p in paragraphs]))

    def get(self, pid: str) -> Paragraph | None:
        return next((p for p in self.paragraphs if p.id == pid), None)

    def _bm25(self, query: str) -> list[tuple[int, float]]:
        n = len(self.paragraphs)
        if not n:
            return []
        avg = sum(self._len) / n or 1.0
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            df = self._df.get(term)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._tf):
                f = tf.get(term)
                if f:
                    scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / avg))
        return sorted(scores.items(), key=lambda x: -x[1])

    def _dense(self, query: str) -> list[tuple[int, float]]:
        if not (self.embedder and self._vecs):
            return []
        q = self.embedder([query])[0]
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        sims = []
        for i, v in enumerate(self._vecs):
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            sims.append((i, sum(a * b for a, b in zip(q, v)) / (qn * vn)))
        return sorted(sims, key=lambda x: -x[1])

    def search(self, query: str, k: int = 8, doc_ids: set[str] | None = None, pool: int = 40) -> list[Hit]:
        fused: dict[int, float] = defaultdict(float)
        for ranking in (self._bm25(query)[:pool], self._dense(query)[:pool]):
            for rank, (i, _) in enumerate(ranking):
                fused[i] += 1.0 / (60 + rank)
        ranked = sorted(fused.items(), key=lambda x: -x[1])
        if doc_ids is not None:
            ranked = [(i, s) for i, s in ranked if self.paragraphs[i].doc_id in doc_ids]
        hits = [Hit(self.paragraphs[i], s) for i, s in ranked[:pool]]
        if self.reranker and hits:
            scores = self.reranker(query, [h.paragraph.text for h in hits])
            hits = [Hit(h.paragraph, s) for h, s in sorted(zip(hits, scores), key=lambda x: -x[1])]
        return hits[:k]
