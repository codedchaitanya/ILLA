"""Client for the India Code portal (https://indiacode.gov.in).

India Code moved from ``www.indiacode.nic.in`` (which now redirects here) to a
DSpace 7 site. Its REST API is public and read-only:

* ``/server/api/discover/search/objects`` searches items (Acts, sections,
  repealed Acts) and accepts Solr field queries such as
  ``dc.identifier.act_id:"..."``.
* ``/server/api/core/items/{uuid}?embed=bundles/bitstreams`` lists an item's
  files. The ``ORIGINAL`` bundle holds the official PDF of the Act.
* ``/server/api/core/bitstreams/{uuid}/content`` downloads a file.

Acts in force sit in the CENTRAL community. Acts repealed by the 2023 criminal
codes (IPC, CrPC, Evidence Act) are only in the "Repeal Laws" collection, as a
PDF of the text as it stood when repealed. The ``TEXT`` bundle that DSpace
extracts is cut at about 100 KB, so the PDF is always parsed instead.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import requests

BASE = "https://indiacode.gov.in"
API = BASE + "/server/api"
REPEAL_LAWS_COLLECTION = "51639377-cbe3-4c6d-91bb-7823ed0ecd14"
ENGLISH_PDF = re.compile(r"^a\d{4}-\d+\.pdf$", re.I)
CONSTITUTION_COLLECTION = "d5475e8d-1998-4ac8-8694-82f941074bb7"


@dataclass(frozen=True)
class ActSource:
    """Where one Act lives on India Code.

    ``item`` pins the exact DSpace item so a rebuild downloads the same file;
    ``title`` is what the item must be called, checked on every download so a
    re-indexed portal cannot silently swap the document.
    """

    act_id: str
    item: str
    title: str


# Checked by hand against the portal on 2026-12-16.
ACT_SOURCES: dict[str, ActSource] = {
    "BNS": ActSource("BNS", "4bb3e636-ed67-4731-8fb1-7ebfd83e1584", "The Bharatiya Nyaya Sanhita, 2023"),
    "BNSS": ActSource("BNSS", "72592ac7-d084-4545-95d3-0c98dc49fac3", "The Bharatiya Nagarik Suraksha Sanhita, 2023"),
    "BSA": ActSource("BSA", "9e461245-2c13-4171-9d9d-267425c01e1d", "The Bharatiya Sakshya Adhiniyam, 2023"),
    "NI": ActSource("NI", "38b01c2d-f1b8-4b1f-a8bf-86b4da3b72a0", "The Negotiable Instruments Act, 1881"),
    "POCSO": ActSource("POCSO", "60dad1b9-bbf1-4310-8fa1-62643beab7a6",
                       "The Protection of Children from Sexual Offences Act, 2012"),
    "IPC": ActSource("IPC", "972afbe0-a2de-415d-9df5-8d70038056ad", "The Indian Penal Code, 45 of 1860 (Rep., Act 45 of 2023)"),
    # The Repeal Laws copy of the CrPC (973d60aa-...) is a poor OCR scan of the
    # 1974 gazette. The same consolidated central text India Code typesets for
    # every Act (amended up to Act 22 of 2018) is filed under the Tripura and
    # Chhattisgarh state pages as "crpc.pdf"; the Tripura item is used.
    "CrPC": ActSource("CrPC", "65ae197e-06e1-4b83-a2c4-79fffb837967", "Code of Criminal Procedure,1973"),
    "IEA": ActSource("IEA", "b62073e0-4d33-4348-8eda-d92af40af24b",
                     "The Indian Evidence Act, 1872, 1 of 1872 (Rep., Act 47 of 2023)"),
    "COI": ActSource("COI", "544213ec-4072-44b2-a6fc-69fb84df2001", "The Constitution of India in English 2026"),
}


class IndiaCodeClient:
    def __init__(self, session: requests.Session | None = None, timeout: int = 120):
        self.s = session or requests.Session()
        self.s.headers.setdefault("Accept", "application/json")
        self.timeout = timeout

    def search(self, query: str, scope: str | None = None, page: int = 0, size: int = 100) -> dict:
        params = {"query": query, "dsoType": "ITEM", "page": page, "size": size}
        if scope:
            params["scope"] = scope
        r = self.s.get(f"{API}/discover/search/objects", params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["_embedded"]["searchResult"]

    def iter_search(self, query: str, scope: str | None = None, size: int = 100):
        page = 0
        while True:
            res = self.search(query, scope, page, size)
            for o in res["_embedded"]["objects"]:
                yield o["_embedded"]["indexableObject"]
            page += 1
            if page >= res["page"]["totalPages"]:
                return

    def item(self, uuid: str) -> dict:
        r = self.s.get(f"{API}/core/items/{uuid}", params={"embed": "bundles/bitstreams"}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def act_sections(self, india_code_act_id: str) -> list[dict]:
        """Section items of an Act in force, as indexed by the portal.

        Used as an independent check on the PDF parse (section count and
        numbers), not as the text source.
        """
        q = f'dc.identifier.act_id:"{india_code_act_id}" AND dc.identifier.collection:SECTION'
        return [flat_metadata(it) for it in self.iter_search(q)]

    def download_pdf(self, src: ActSource, dest_dir: Path) -> "Downloaded":
        meta = self.item(src.item)
        title = meta.get("name") or ""
        if title.strip() != src.title:
            raise ValueError(f"{src.act_id}: item {src.item} is now titled {title!r}, expected {src.title!r}")
        pdfs = [
            bs
            for b in meta["_embedded"]["bundles"]["_embedded"]["bundles"] if b["name"] == "ORIGINAL"
            for bs in b["_embedded"]["bitstreams"]["_embedded"]["bitstreams"] if bs["name"].lower().endswith(".pdf")
        ]
        # In-force Acts carry an English PDF named like the Act (a2023-45.pdf,
        # A1860-45.pdf) and a Hindi one (H2023-45.pdf, Hh202345.pdf, 202346.pdf).
        if len(pdfs) > 1:
            pdfs = [bs for bs in pdfs if ENGLISH_PDF.match(bs["name"])]
        if len(pdfs) != 1:
            raise ValueError(f"{src.act_id}: expected one PDF in the ORIGINAL bundle, found {len(pdfs)}")
        bs = pdfs[0]
        url = f"{API}/core/bitstreams/{bs['uuid']}/content"
        dest = Path(dest_dir) / f"{src.act_id}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = self.s.get(url, timeout=self.timeout)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return Downloaded(
            act_id=src.act_id, path=dest, url=url, item_url=f"{BASE}/items/{src.item}",
            file_name=bs["name"], sha256=hashlib.sha256(r.content).hexdigest(),
            metadata=flat_metadata(meta),
        )


@dataclass
class Downloaded:
    act_id: str
    path: Path
    url: str
    item_url: str
    file_name: str
    sha256: str
    metadata: dict


def flat_metadata(item: dict) -> dict:
    md = item.get("metadata", {})
    out = {k: (v[0]["value"] if len(v) == 1 else [x["value"] for x in v]) for k, v in md.items() if v}
    out["uuid"] = item.get("uuid")
    out["name"] = item.get("name")
    return out
