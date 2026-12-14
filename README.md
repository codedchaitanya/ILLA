# ILLA: Indian litigation assistant

ILLA is being rebuilt as a product for litigators: upload a case file, pick a side, draft arguments for that side
(and, if asked, the other side), log hearing updates, and keep a memory of the matter across hearings.

This README describes the new structure. **No accuracy figures are reported yet.** Every number ILLA publishes will
come from the evaluation harness in this repository, with its config and predictions saved next to it.

## Status

| Part | State |
|---|---|
| Data pipelines (AWS Open Data court judgments, India Code statutes) | Built, offline-tested; downloads need network access |
| Point-in-time statute store, IPC/CrPC/IEA → BNS/BNSS/BSA mapping, date rules | Built; mapping is a seed until checked against the official MHA tables |
| Victim-name redaction (BNS s.72 / POCSO s.23) | Built, rule-based |
| Citation parser and verifier (grounding, statutes, cases, support) | Built; case index and support model plug in later |
| Evaluation harness (BhashaBench-Legal runner, ILLA-Bench argument builder, contamination check, metrics) | Built; baselines wait for a GPU |
| Model training (Qwen3.5 9B, then Qwen3.5 35B-A3B; one litigation adapter + task adapters) | Next |
| Serving (vLLM multi-LoRA), matter workspace, case memory | Next; `api/`, `core/` and `ui/` are the legacy prototype |

## Layout

```
illa/                    new core library
  provenance.py          source + licence tag carried by every record; unknown sources are rejected
  sources/
    aws_judgments.py     Supreme Court and High Court judgments from AWS Open Data (CC-BY-4.0)
    india_code.py        section parser for Act text from India Code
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
data/law/                acts, judicial events and the correspondence seed
scripts/                 fetch_judgments, build_argument_bench, run_bhashabench, check_contamination
tests/illa/              offline tests for everything above
api/ core/ db/ ui/       legacy prototype, to be replaced by the serving revamp
training/                legacy 12-domain trainer, to be replaced
```

## Data sources

- **Judgments:** [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) and
  [Indian High Court Judgments](https://registry.opendata.aws/indian-high-court-judgments/) on AWS Open Data, both
  CC-BY-4.0 and sourced from eCourts. The earlier Indian Kanoon scrape and the data built from it have been removed.
- **Statutes:** India Code and the Gazette of India.
- Every record carries a `provenance` block (source, licence, attribution, URL, retrieval time).

## Running

```bash
pip install -r requirements.txt pytest
pytest tests/illa -q

# sample 200 Supreme Court judgments from 2023 (needs access to *.amazonaws.com)
python scripts/fetch_judgments.py --court sc --years 2023 --limit 200

# draft argument items for ILLA-Bench (each needs a human check)
python scripts/build_argument_bench.py data/corpus/sc/2023.jsonl

# BhashaBench-Legal: a local export with the echo floor, or a model on a GPU box
python scripts/run_bhashabench.py --data bb_legal.jsonl --backend echo
python scripts/run_bhashabench.py --hf --backend vllm --model <hf-model-id>

# remove training rows that overlap any held-out set
python scripts/check_contamination.py --train train.jsonl --eval bench.jsonl --out train.clean.jsonl
```

## Known gaps

- The old → new code mapping in `data/law/correspondence_seed.csv` is hand-written and marked `verified=false`.
  It must be replaced with the official correspondence tables before release.
- The judicial events in `data/law/events.jsonl` are seed entries to verify.
- BhashaBench column names are defaults; check them against the dataset card on first download.
- Date rules for matters that straddle 1 July 2024 are flagged for review rather than decided.

---

**Chaitanya Roy** · [GitHub](https://github.com/codedchaitanya) ·
[LinkedIn](https://www.linkedin.com/in/chaitanya-roy-a8b756257/)
