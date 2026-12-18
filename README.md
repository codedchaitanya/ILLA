# ILLA: Indian litigation assistant

ILLA is being rebuilt as a product for litigators: upload a case file, pick a side, draft arguments for that side
(and, if asked, the other side), log hearing updates, and keep a memory of the matter across hearings.

This README describes the new structure. **No accuracy figures are reported yet.** Every number ILLA publishes will
come from the evaluation harness in this repository, with its config and predictions saved next to it.

## Status

| Part | State |
|---|---|
| Data pipelines (AWS Open Data court judgments, India Code statutes) | Built; judgment pipeline checked on real Supreme Court files |
| Point-in-time statute store, IPC/CrPC/IEA → BNS/BNSS/BSA mapping, date rules | Built; mapping is a seed until checked against the official MHA tables |
| Victim-name redaction (BNS s.72 / POCSO s.23) | Built, rule-based |
| Citation parser and verifier (grounding, statutes, cases, support) | Built; case index and support model plug in later |
| Evaluation harness (BhashaBench-Legal runner, ILLA-Bench argument builder, contamination check, metrics) | Built; baselines wait for a GPU |
| Training data builders and QLoRA trainer (one litigation adapter + argument and hearing task adapters) | Built, dry-run tested; real runs wait for a GPU |
| Matter workspace API, case index, case memory, argument chat, hearing log | Built; tested end to end with a stand-in model |
| Model serving (vLLM multi-LoRA) | Client and launch script written; not yet run on a GPU |
| Web front end (matter workspace page served by the API) | Built; checked in a browser in demo mode |

## Layout

```
illa/                    new core library
  provenance.py          source + licence tag carried by every record; unknown sources are rejected
  sources/
    aws_judgments.py     Supreme Court and High Court judgments from AWS Open Data (CC-BY-4.0)
    cleaning.py          strips report page furniture; separates headnote from judgment body
    india_code.py        section parser for Act text from India Code
    india_code_portal.py India Code portal client (indiacode.gov.in); each Act's item is pinned
    india_code_pdf.py    India Code PDFs → body text + amendment footnotes with w.e.f. dates
    bprd.py              official BPR&D correspondence tables (BNS/IPC, BNSS/CrPC, BSA/IEA)
  law/
    models.py            Act, SectionVersion (valid_from / valid_to), JudicialEvent
    store.py             StatuteStore.get(act, section, on_date)
    correspondence.py    old ↔ new code mapping, shown as "IPC 420 (now BNS 318(4))"
    date_rules.py        offence date → substantive law; BNSS s.531 → procedure
  redaction/victim.py    victim-identity redaction for sexual-offence and POCSO matters
  citations/
    parser.py            statute and case citation extraction (AIR, SCC, INSC, SCC OnLine, HC neutral)
    verifier.py          [cite:ID] grounding, statute and case resolution, support check
  evals/
    bhashabench.py       BhashaBench-Legal runner (echo, vLLM, OpenAI-compatible backends)
    builders/arguments.py  ILLA-Bench argument items from judgments
    contamination.py     n-gram train/eval overlap filter
    metrics.py           letter extraction, field F1, ROUGE-L, token F1
  taxonomy/              practice areas (bail, s.138, MACT, consumer, writs, ...) and a keyword tagger
  ingest/                case-file ingestion (text, redaction, paragraphs), map-reduce summary, OCR
  retrieval/index.py     paragraph IDs, page tree, BM25 + embedding fusion, reranker hook
  matter/                matter store (SQLite) and the memory block that opens every prompt
  chat/
    arguments.py         interactive argument flow: own side, optional opponent, reply
    hearing.py           court order -> hearing log entry, dates cross-checked by rule
  serving/client.py      vLLM client; one task adapter per request
  api/app.py             HTTP API over all of the above; serves the web page at /
  web/index.html         matter workspace page (no build step)
  serving/demo.py        demo mode: rule-based stand-in so the product can be clicked through without a GPU
  training/
    schema.py            chat-format examples; each task maps to one adapter
    prompts.py           system prompts shared by training and the product
    builders/            examples from judgments, statutes, hearing orders and exam questions
    mix.py               contamination filter, exam cap, train/validation split by judgment
training/
  train.py               QLoRA trainer (loss on answers only), with --dry-run
  configs/               one YAML per run
data/law/                acts, sections (9 Acts), amendments, official correspondence table, judicial events
scripts/                 fetch_judgments, fetch_statutes, fetch_correspondence, fetch_bhashabench,
                         build_argument_bench, run_bhashabench, check_contamination, build_exam_mcqs
tests/illa/              offline tests for everything above
docker/                  API image, compose file and the vLLM launch script
```

## Data sources

- **Judgments:** [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) and
  [Indian High Court Judgments](https://registry.opendata.aws/indian-high-court-judgments/) on AWS Open Data, both
  CC-BY-4.0 and sourced from eCourts. The earlier Indian Kanoon scrape and the data built from it have been removed.
- **Statutes:** India Code and the Gazette of India.
- Every record carries a `provenance` block (source, licence, attribution, URL, retrieval time).

## How a matter works

1. Create a matter with the side you act for, the court and the key dates.
2. Upload the case file. It is split into paragraphs with IDs like `d_ab12:p3:2` (document, page, paragraph),
   indexed at once and summarised in the background. Sexual-offence files are redacted first.
3. Ask for arguments on an issue. ILLA drafts your side from retrieved passages and cites them as `[cite:ID]`.
   It then asks whether to draft the other side's arguments or take them from you, and drafts the reply.
4. Every draft comes back with citation findings: passages it cited that were not retrieved, provisions not in
   force on the offence date, provisions struck down, and old-code sections with their new-code counterparts.
5. Paste an order to log a hearing. Dates are cross-checked against the order text.
6. Each prompt opens with the matter's memory: profile, applicable codes, hearing log, notes and documents.

## Running

```bash
pip install -r requirements-api.txt pytest
pytest tests/illa -q

# API (needs a model server for drafting; upload and search work without one)
cp .env.example .env
ILLA_LLM_URL=http://gpu-host:8000/v1 uvicorn illa.api.app:app --port 8080

# or, with no model: demo mode. Open http://localhost:8080
# Drafts in demo mode are placeholder text stitched from the case file and are labelled as such.
ILLA_DEMO=1 uvicorn illa.api.app:app --port 8080

# sample 200 Supreme Court judgments from 2023 (needs access to *.amazonaws.com)
python scripts/fetch_judgments.py --court sc --years 2023 --limit 200

# statutes from India Code (BNS, BNSS, BSA, IPC, CrPC, Evidence Act, NI Act, POCSO, Constitution)
# and the official old → new correspondence tables (needs indiacode.gov.in and bprd.mha.gov.in)
python scripts/fetch_statutes.py
python scripts/fetch_correspondence.py

# draft argument items for ILLA-Bench (each needs a human check)
python scripts/build_argument_bench.py data/corpus/sc/2023.jsonl

# BhashaBench-Legal (gated: needs HF_TOKEN from an account that accepted the terms)
python scripts/fetch_bhashabench.py
python scripts/run_bhashabench.py --data data/bench/bhashabench/bhashabench_legal.jsonl --backend echo
python scripts/run_bhashabench.py --hf --backend vllm --model <hf-model-id>

# training files for one adapter, then check them without a GPU
python scripts/build_training_data.py --adapter litigation --corpus data/corpus/sc/2023.jsonl \
    --heldout data/bench/arguments.jsonl --out data/sft/litigation
python training/train.py --config training/configs/qwen35_9b_litigation.yaml --dry-run

# remove training rows that overlap any held-out set
python scripts/check_contamination.py --train train.jsonl --eval bench.jsonl --out train.clean.jsonl
```

## Training data

Every target is text a court, the legislature or the official reporter wrote, and nothing is a raw
"continue the text" target. The one templated task is exam_mcq (below): its questions are built from fixed
templates, but every answer and explanation is taken from the provision text or the official table.

| Task | Input | Target | Adapter |
|---|---|---|---|
| summarise | judgment body | headnote of the official report | litigation |
| court_reasoning | facts + both sides' submissions | the court's analysis | litigation |
| statute_qa | provision and date | full provision text | litigation |
| code_mapping | old-code section | new-code section (verified rows only) | litigation |
| exam_mcq | exam-style MCQ built from a provision or the official table | explanation quoted from the source, then answer (capped at 8% of the mix) | litigation |
| argue | facts + side | that side's recorded submissions | arguments |
| rebut | facts + the other side's submissions | this side's submissions | arguments |
| hearing_update | court order | structured JSON update | hearing |

## Exam questions

`scripts/build_exam_mcqs.py` builds exam-style MCQs from `data/law` and drops any that overlap BhashaBench-Legal
(question alone, or question with options). Pass its output to `build_training_data.py --extra`.

```bash
python scripts/build_exam_mcqs.py --out data/sft/exam_mcq.jsonl
python scripts/build_training_data.py --adapter litigation --extra data/sft/exam_mcq.jsonl ... --out data/sft/litigation
```

Four kinds, each with four options and the provision's own words as the explanation: which section deals with a
subject, what a section deals with (Acts in force: BNS, BNSS, BSA, Constitution, NI Act, POCSO), and which new
section an IPC/CrPC/IEA section corresponds to and the reverse (verified one-to-one rows of the BPR&D table only;
splits and merges are left out). Distractors come from the same chapter or are the numerically nearest sections.
A build on 2026-12-16 gave 5,741 items; 10 (0.17%) overlapped BhashaBench-Legal and were dropped, leaving 5,731.
At the 8% cap, a litigation mix built from `data/law` alone takes 386 of them.

Past exam papers are not used. AIBE papers are the Bar Council of India's and CLAT papers the Consortium of
NLUs'; the copies on Hugging Face are non-commercial (CC-BY-NC), no-derivatives (CC-BY-ND), or carry no licence,
and none has written explanations. They also overlap the benchmark: matched by question and options, 74% of
AIBE XVI, 54% of AIBE XVII, 45% of AIBE XVIII, 54% of AIBE XIX and 58% of CLAT 2024 UG are in BhashaBench-Legal.

## Known gaps

- The argument splitter is rule-based. On a first sample of 40 Supreme Court judgments from 2023 it split 9
  cleanly and skipped the rest. Items it produces are drafts for human review.
- Hearing-update gold labels need advocates. The rule-based labeller only fills dates.
- `Qwen/Qwen3.5-9B` (and `Qwen/Qwen3.5-9B-Base`) exist on Hugging Face, checked 2026-12-16.

- Statute texts are India Code's consolidated text (today's, or as on repeal). Earlier versions are rebuilt
  from the amendment footnotes (`illa/law/history.py`): substituted words go back to the quoted old words,
  inserted words come out, omitted words go back in. 354 earlier versions are rebuilt (`"reconstructed": true`).
  Where a footnote does not give the old words (e.g. "Clause (i) omitted by Act 22 of 2018"), the rebuild
  stops and the store answers "no version in force" for earlier dates. 14 sections have such a gap after
  1 January 2016 (IPC 376, 5 POCSO sections, 8 Constitution articles), listed in `statute_sources.json`.
- State amendments that India Code prints inside a central Act (e.g. Gujarat's IPC 379A) are kept as notes
  under the section they amend, not as central sections.
- The CrPC text is the central consolidation filed under India Code's Tripura page (the copy in its
  "Repeal Laws" collection is an unreadable scan). It carries amendments up to Act 22 of 2018, not the
  2019 Jammu and Kashmir adaptation.
- Parse checks are in `data/law/statute_sources.json`: 8 of 9 Acts match their arrangement of sections; the
  Constitution misses articles 238, 268A and 359A (all omitted articles).
- `data/law/correspondence.csv` transcribes the BPR&D tables (section pairs `verified=true`); its `relation`
  column is derived from the table's comparison note. Old sections the table does not list (41 IPC, 10 CrPC,
  6 IEA, in `correspondence_report.json`) are left out; some were omitted by the new codes (IPC 124A, 377,
  497), others are gaps in the table (IPC 143), so each needs a person to check.
- The judicial events in `data/law/events.jsonl` are seed entries to verify.
- BhashaBench-Legal is pinned to one revision (24,365 items: 17,047 English, 7,318 Hindi). It repeats
  itself: 1,362 items share a normalised question with another item, 533 of them with the same options too.
  Reported accuracy counts every item as published.
- Date rules for matters that straddle 1 July 2024 are flagged for review rather than decided.

---

**Chaitanya Roy** · [GitHub](https://github.com/codedchaitanya) ·
[LinkedIn](https://www.linkedin.com/in/chaitanya-roy-a8b756257/)

## Smoke test on a free GPU

`notebooks/kaggle_smoke_test.ipynb` runs the whole training path on a free Kaggle T4: it fetches 20 judgments, builds the
training file, trains 20 steps with `training/configs/smoke_t4.yaml`, saves the adapter and generates one answer with
`training/try_adapter.py`. It proves the pipeline works before paid GPU time is used. The adapter it produces is not a
usable model and its output is not a quality result.
