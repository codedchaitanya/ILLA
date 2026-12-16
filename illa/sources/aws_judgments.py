"""Download and normalise judgments from the AWS Open Data court datasets.

Two public, CC-BY-4.0 buckets (no AWS account needed):

* ``indian-supreme-court-judgments`` - Supreme Court, 1950 onwards, English and
  regional languages. Layout: ``data/tar/year=YYYY/english/english.tar`` (or
  ``part-*.tar`` listed in ``english.index.json``) and
  ``metadata/parquet/year=YYYY/metadata.parquet``.
* ``indian-high-court-judgments`` - 25 High Courts, ~1.4 TiB in total. Layout:
  ``data/tar/`` partitioned by ``year=``/``court=``/``bench=`` and
  ``metadata/parquet/``. Always pull a filtered sample, never the whole bucket.

All access is plain HTTPS against ``https://<bucket>.s3.amazonaws.com``, so the
only network requirement is that host. Output is one JSONL record per judgment
with the text layer extracted and a provenance tag.
"""
from __future__ import annotations

import json
import re
import logging
import tarfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from illa.provenance import Provenance

logger = logging.getLogger(__name__)

SC_BUCKET = "indian-supreme-court-judgments"
HC_BUCKET = "indian-high-court-judgments"
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def bucket_url(bucket: str) -> str:
    return f"https://{bucket}.s3.amazonaws.com"


def sc_tar_index_url(year: int, language: str = "english") -> str:
    return f"{bucket_url(SC_BUCKET)}/data/tar/year={year}/{language}/{language}.index.json"


def sc_tar_url(year: int, language: str = "english", part: str | None = None) -> str:
    name = part or f"{language}.tar"
    return f"{bucket_url(SC_BUCKET)}/data/tar/year={year}/{language}/{name}"


def sc_metadata_url(year: int) -> str:
    return f"{bucket_url(SC_BUCKET)}/metadata/parquet/year={year}/metadata.parquet"


def tar_parts_from_index(index: dict, language: str = "english") -> list[str]:
    """Return the tar file names an index lists.

    V2 indexes carry a ``parts`` list (entries may be strings or dicts with a
    ``name``/``file`` key). Older single-archive years have no parts list, in
    which case the single ``<language>.tar`` is used.
    """
    parts = index.get("parts")
    if not parts:
        return [f"{language}.tar"]
    names: list[str] = []
    for part in parts:
        if isinstance(part, str):
            names.append(part)
        elif isinstance(part, dict):
            name = part.get("name") or part.get("file") or part.get("path")
            if name:
                names.append(Path(name).name)
    return names


def parse_list_objects(xml_text: str) -> tuple[list[dict], str | None]:
    """Parse one S3 ListObjectsV2 page. Returns (objects, next_continuation_token)."""
    root = ET.fromstring(xml_text)
    objects = []
    for item in root.findall("s3:Contents", _S3_NS):
        objects.append(
            {
                "key": item.findtext("s3:Key", default="", namespaces=_S3_NS),
                "size": int(item.findtext("s3:Size", default="0", namespaces=_S3_NS)),
            }
        )
    truncated = root.findtext("s3:IsTruncated", default="false", namespaces=_S3_NS) == "true"
    token = root.findtext("s3:NextContinuationToken", default=None, namespaces=_S3_NS)
    return objects, (token if truncated else None)


def list_objects(bucket: str, prefix: str, session=None, max_keys: int = 1000) -> Iterator[dict]:
    """List public objects under a prefix (anonymous ListObjectsV2 over HTTPS)."""
    import requests

    http = session or requests.Session()
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)}
        if token:
            params["continuation-token"] = token
        resp = http.get(bucket_url(bucket), params=params, timeout=60)
        resp.raise_for_status()
        objects, token = parse_list_objects(resp.text)
        yield from objects
        if not token:
            return


def download(url: str, dest: Path, session=None, chunk: int = 1 << 20) -> Path:
    """Stream a URL to disk, skipping the download if the file already exists."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("exists, skipping: %s", dest)
        return dest
    http = session or requests.Session()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with http.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for block in resp.iter_content(chunk):
                fh.write(block)
    tmp.rename(dest)
    return dest


def safe_extract_pdfs(tar_path: Path, out_dir: Path, limit: int | None = None) -> list[Path]:
    """Extract only regular ``.pdf`` members, refusing absolute paths and ``..``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    written: list[Path] = []
    with tarfile.open(tar_path) as tar:
        for member in tar:
            if limit is not None and len(written) >= limit:
                break
            if not member.isfile() or not member.name.lower().endswith(".pdf"):
                continue
            parts = Path(member.name).parts
            target = (out_dir / Path(member.name).name).resolve()
            if member.name.startswith(("/", "\\")) or ".." in parts or root not in target.parents:
                logger.warning("skipping unsafe member %s", member.name)
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            target.write_bytes(src.read())
            written.append(target)
    return written


@dataclass
class ExtractedText:
    pages: list[str]

    @property
    def text(self) -> str:
        return "\n\n".join(self.pages)

    @property
    def needs_ocr(self) -> bool:
        # A scanned PDF has (almost) no text layer.
        return sum(len(p.strip()) for p in self.pages) < 200


def extract_pdf_text(pdf_path: Path) -> ExtractedText:
    """Read the text layer page by page (PyMuPDF if present, else pypdf)."""
    try:
        import fitz  # PyMuPDF

        with fitz.open(str(pdf_path)) as doc:
            return ExtractedText([page.get_text() for page in doc])
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return ExtractedText([page.extract_text() or "" for page in reader.pages])


def build_record(
    pdf_path: Path,
    court: str,
    source: str,
    url: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """One normalised judgment record. Full text is kept per page so later
    stages can cite page numbers."""
    extracted = extract_pdf_text(pdf_path)
    meta = metadata or {}
    return {
        "id": f"{source}:{pdf_path.stem}",
        "court": court,
        "title": meta.get("title"),
        "cnr": meta.get("cnr"),
        "citation": meta.get("citation"),
        "decision_date": normalise_date(meta.get("decision_date")),
        "neutral_citation": meta.get("case_id"),
        "disposal": meta.get("disposal_nature"),
        "judges": meta.get("judge"),
        "language": meta.get("language", "english"),
        "pages": extracted.pages,
        "needs_ocr": extracted.needs_ocr,
        "provenance": Provenance.for_source(source, url=url).model_dump(),
    }


def normalise_date(value) -> str | None:
    """'30-11-2023' or '2023-11-30...' -> '2023-11-30'."""
    if not value:
        return None
    text = str(value)
    m = re.match(r"(\d{2})-(\d{2})-(\d{4})", text)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    m = re.match(r"\d{4}-\d{2}-\d{2}", text)
    return m.group(0) if m else None


def metadata_for(meta: dict[str, dict], pdf_stem: str) -> dict | None:
    """Metadata rows are keyed without the language suffix ('2023_16_872_887_EN' -> '2023_16_872_887')."""
    return meta.get(pdf_stem) or meta.get(re.sub(r"_[A-Z]{2,3}$", "", pdf_stem))


def load_sc_metadata(parquet_path: Path) -> dict[str, dict]:
    """Map PDF file stem -> metadata row, using the ``path`` column."""
    import pandas as pd

    frame = pd.read_parquet(parquet_path)
    rows: dict[str, dict] = {}
    for row in frame.to_dict(orient="records"):
        path = row.get("path") or ""
        if path:
            rows[Path(str(path)).stem] = row
    return rows


def write_jsonl(records: Iterable[dict], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count
