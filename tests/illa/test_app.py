import json
from datetime import date

from fastapi.testclient import TestClient

from illa.api.app import create_app
from illa.chat.arguments import ASK_OPPONENT
from illa.ingest.pipeline import ingest_pages, summarise_document
from illa.matter.memory import memory_block
from illa.matter.store import MatterStore
from illa.retrieval.index import HybridIndex, split_paragraphs
from illa.serving.client import FakeLLM

PAGES = [
    "FIR No. 12 of 2023.\n\n1. The accused Ravi was arrested on 14 March 2023 near the bus stand.\n\n"
    "2. The complainant states that a cheque of Rs. 5,00,000 was dishonoured for insufficient funds.",
    "3. The Sessions Court refused bail on 2 April 2023, noting the recovery of the weapon.\n\n"
    "4. The accused has been in custody for nine months and the charge sheet has been filed.",
]


def responder(messages, adapter):
    user = messages[-1]["content"]
    if adapter == "hearing":
        return json.dumps({"order_date": "2025-03-05", "next_date": "2025-04-13", "purpose_of_next_date": "arguments",
                           "appearances": [], "directions": ["reply to be filed"], "interim_relief": None,
                           "status": "adjourned"})
    if "Summarise" in user:
        return "- Accused arrested in March 2023 [cite:%s]" % user.split("[")[1].split("]")[0]
    ids = [seg.split("]")[0] for seg in user.split("CASE FILE PASSAGES:")[1].split("[")[1:] if ":p" in seg.split("]")[0]]
    if "reply for the" in user:
        return f"1. Their point on the weapon fails; custody is nine months [cite:{ids[0]}]. See Section 439 CrPC."
    if "strongest submissions for the" in user:
        return f"1. The recovery of the weapon shows a prima facie case [cite:{ids[0]}]."
    return f"1. The accused has been in custody for nine months [cite:{ids[0]}]. 2. Section 302 IPC is not made out [cite:ghost:p9:1]."


def test_split_and_hybrid_search_with_dense_fusion():
    ps = split_paragraphs("d", PAGES)
    assert ps[0].id == "d:p1:1" and ps[-1].page == 2
    ix = HybridIndex(embedder=lambda texts: [[float("bail" in t.lower()), float("cheque" in t.lower())] for t in texts])
    ix.add(ps)
    assert "refused bail" in ix.search("bail refused by sessions court", k=1)[0].paragraph.text
    assert ix.search("cheque", k=3, doc_ids={"other"}) == []


def test_store_memory_and_summary():
    store = MatterStore()
    m = store.create_matter("State v. Ravi", "defence", court="Sessions Court, Pune", offence_date="2023-03-10",
                            proceeding_started="2023-03-11")
    info = ingest_pages(store, m["id"], "fir.pdf", PAGES)
    assert info["paragraphs"] >= 4 and not info["needs_ocr"]
    store.update_profile(m["id"], accused="Ravi", charges="IPC 302")
    store.add_hearing(m["id"], {"order_date": "2023-04-02", "status": "bail refused", "next_date": "2023-05-01"})
    block = memory_block(store, m["id"])
    assert "We act for: the defence" in block and "IPC (offence dated 2023-03-10), CrPC" in block
    assert "bail refused" in block and "fir.pdf" in block
    summary = summarise_document(store, FakeLLM(responder), m["id"], info["doc_id"])
    assert "[cite:" in summary and store.documents(m["id"])[0]["status"] == "summarised"


def test_redaction_on_ingest():
    store = MatterStore()
    m = store.create_matter("State v. X", "prosecution")
    pages = ["Charge under Section 376 IPC. The prosecutrix, namely Sunita Devi, deposed that the accused threatened her at home."]
    ingest_pages(store, m["id"], "cs.pdf", pages)
    assert all("Sunita" not in p.text for p in store.paragraphs(m["id"]))


def _client():
    store = MatterStore()
    llm = FakeLLM(responder)
    return TestClient(create_app(store, llm, api_key="k")), store, llm


def test_api_full_flow_draft_opponent():
    c, store, llm = _client()
    h = {"x-api-key": "k"}
    assert c.get("/matters").status_code == 401
    assert c.post("/matters", json={"title": "t", "side": "judge"}, headers=h).status_code == 422
    mid = c.post("/matters", json={"title": "State v. Ravi", "side": "defence", "offence_date": "2023-03-10"},
                 headers=h).json()["id"]
    up = c.post(f"/matters/{mid}/documents", files={"file": ("fir.txt", "\n\n".join(PAGES).encode())}, headers=h).json()
    assert up["paragraphs"] >= 4
    assert c.get(f"/matters/{mid}/search", params={"q": "custody nine months"}, headers=h).json()[0]["page"] == 1
    tree = c.get(f"/matters/{mid}/documents/{up['doc_id']}/tree", headers=h).json()
    assert tree[up["doc_id"]][0]["paragraphs"][0]["id"].endswith(":p1:1")

    t1 = c.post(f"/matters/{mid}/arguments", json={"issue": "regular bail, custody nine months"}, headers=h).json()
    assert t1["stage"] == "awaiting_opponent_choice" and t1["question"] == ASK_OPPONENT
    own = t1["drafts"][0]
    statuses = {(f["kind"], f["status"]) for f in own["findings"]}
    assert ("grounding", "verified") in statuses and ("grounding", "ungrounded") in statuses and own["ok"] is False
    assert any("IPC 302 (now BNS 103(1))" in n for n in own["code_notes"])
    assert llm.calls[-1][1] == "arguments"

    t2 = c.post(f"/matters/{mid}/arguments/reply", json={"text": "draft"}, headers=h).json()
    assert [d["kind"] for d in t2["drafts"]] == ["opponent", "rebuttal"] and t2["drafts"][0]["side"] == "prosecution"
    assert c.post(f"/matters/{mid}/arguments/reply", json={"text": "draft"}, headers=h).status_code == 409
    opened = c.get(f"/matters/{mid}", headers=h).json()
    assert "opponent's case was drafted" in opened["memory"] and len(opened["messages"]) >= 4


def test_api_lawyer_provides_opponent_and_hearing_log():
    c, store, llm = _client()
    h = {"x-api-key": "k"}
    mid = c.post("/matters", json={"title": "State v. Ravi", "side": "defence"}, headers=h).json()["id"]
    c.post(f"/matters/{mid}/documents", files={"file": ("fir.txt", "\n\n".join(PAGES).encode())}, headers=h)
    c.post(f"/matters/{mid}/arguments", json={"issue": "bail"}, headers=h)
    theirs = "The prosecution says the weapon was recovered at the instance of the accused and witnesses may be influenced."
    t = c.post(f"/matters/{mid}/arguments/reply", json={"text": theirs}, headers=h).json()
    assert [d["kind"] for d in t["drafts"]] == ["rebuttal"]
    assert theirs in llm.calls[-1][0][-1]["content"]
    assert store.get_matter(mid)["state"]["opponent_source"] == "provided"

    order = "Order dated 05.03.2025. Reply to be filed. List on 12th April, 2025 for arguments."
    entry = c.post(f"/matters/{mid}/hearings", json={"text": order}, headers=h).json()
    assert entry["order_date"] == "2025-03-05" and entry["next_date"] == "2025-04-13"
    assert any("next_date" in f and "2025-04-12" in f for f in entry["needs_confirmation"])
    assert len(c.get(f"/matters/{mid}/hearings", headers=h).json()) == 1


def test_web_page_config_and_passage_lookup():
    c, store, llm = _client()
    h = {"x-api-key": "k"}
    page = c.get("/")
    assert page.status_code == 200 and "Matter workspace" in page.text
    assert c.get("/config").json() == {"auth_required": True, "model_mode": "model"}
    mid = c.post("/matters", json={"title": "State v. Ravi", "side": "defence"}, headers=h).json()["id"]
    up = c.post(f"/matters/{mid}/documents", files={"file": ("fir.txt", "\n\n".join(PAGES).encode())}, headers=h).json()
    p = c.get(f"/matters/{mid}/paragraphs/{up['doc_id']}:p1:1", headers=h).json()
    assert p["page"] == 1 and p["doc_name"] == "fir.txt"
    assert c.get(f"/matters/{mid}/paragraphs/nope:p1:1", headers=h).status_code == 404
    c.post(f"/matters/{mid}/arguments", json={"issue": "bail"}, headers=h)
    msgs = c.get(f"/matters/{mid}", headers=h).json()["messages"]
    assert msgs[-1]["meta"]["draft"]["kind"] == "own" and msgs[-1]["meta"]["draft"]["passages"]


def test_demo_mode_runs_the_flow_and_is_labelled(monkeypatch):
    from illa.serving.demo import LABEL

    monkeypatch.setenv("ILLA_DEMO", "1")
    monkeypatch.delenv("ILLA_LLM_URL", raising=False)
    c = TestClient(create_app(MatterStore(), api_key=""))
    assert c.get("/config").json() == {"auth_required": False, "model_mode": "demo"}
    mid = c.post("/matters", json={"title": "State v. Ravi", "side": "defence"}).json()["id"]
    c.post(f"/matters/{mid}/documents", files={"file": ("fir.txt", "\n\n".join(PAGES).encode())})
    t = c.post(f"/matters/{mid}/arguments", json={"issue": "bail custody nine months"}).json()
    d = t["drafts"][0]
    assert d["text"].startswith(LABEL) and d["ok"] and d["findings"]
    t2 = c.post(f"/matters/{mid}/arguments/reply", json={"text": "draft"}).json()
    assert [x["kind"] for x in t2["drafts"]] == ["opponent", "rebuttal"]
    e = c.post(f"/matters/{mid}/hearings", json={"text": "Order dated 05.03.2025. List on 12th April, 2025."}).json()
    assert e["next_date"] == "2025-04-12"


def test_no_model_and_no_demo_gives_503(monkeypatch):
    monkeypatch.delenv("ILLA_DEMO", raising=False)
    monkeypatch.delenv("ILLA_LLM_URL", raising=False)
    c = TestClient(create_app(MatterStore(), api_key=""))
    assert c.get("/config").json()["model_mode"] == "none"
    mid = c.post("/matters", json={"title": "t", "side": "defence"}).json()["id"]
    assert c.post(f"/matters/{mid}/arguments", json={"issue": "bail"}).status_code == 503
