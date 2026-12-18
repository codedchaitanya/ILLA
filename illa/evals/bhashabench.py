"""BhashaBench-Legal runner.

Loads the benchmark (from the Hugging Face hub or a local JSONL/Parquet export),
prompts a model, extracts the chosen letter and reports accuracy overall, per
language and per subject domain.

The column names below match the dataset at revision ``HF_REVISION`` (checked on
download, 2026-12-16). Override with ``ColumnMap`` if a later revision changes
them. Only numbers produced by this runner, with the config saved next to them,
are reported.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol

from illa.evals.metrics import extract_letter, grouped_accuracy
from illa.evals.schema import MCQItem, MCQResult

HF_DATASET = "bharatgenai/BhashaBench-Legal"
HF_REVISION = "2e51d8ee7189d50f19d931223780789bbaf3f984"
HF_CONFIGS = ("English", "Hindi")
# The dataset stores ISO codes; reports use the names.
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi"}

PROMPT = (
    "You are answering a multiple-choice question on Indian law.\n"
    "Question: {question}\n{options}\n"
    "Reply with the letter of the correct option only."
)


@dataclass
class ColumnMap:
    id: str = "id"
    question: str = "question"
    options: tuple[str, ...] = ("option_a", "option_b", "option_c", "option_d")
    answer: str = "correct_answer"
    language: str = "language"
    domain: str = "subject_domain"
    question_type: str = "question_type"


def to_items(rows: Iterable[dict], cols: ColumnMap = ColumnMap(), source: str = HF_DATASET) -> list[MCQItem]:
    items = []
    letters = "ABCDEFGH"
    for i, r in enumerate(rows):
        opts = {letters[j]: str(r[c]) for j, c in enumerate(cols.options) if r.get(c) not in (None, "")}
        ans = str(r[cols.answer]).strip()
        # Answers are sometimes given as the option text or as "option_b".
        if ans.upper() not in opts:
            for letter, text in opts.items():
                if ans == text or ans.lower() in {f"option_{letter.lower()}", f"option {letter.lower()}"}:
                    ans = letter
                    break
        items.append(
            MCQItem(
                id=str(r.get(cols.id, i)),
                question=str(r[cols.question]),
                options=opts,
                answer=ans.upper(),
                language=language_name(r.get(cols.language, "English")),
                domain=str(r.get(cols.domain, "unknown")),
                question_type=str(r.get(cols.question_type) or "MCQ"),
                source=source,
            )
        )
    return items


def language_name(code) -> str:
    code = str(code or "English")
    return LANGUAGE_NAMES.get(code.lower(), code)


def load_local(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_hf(split: str = "test", configs: Iterable[str] = HF_CONFIGS,
            revision: str = HF_REVISION) -> list[dict]:  # pragma: no cover - network
    """Gated dataset: needs HF_TOKEN and the terms accepted on the dataset page."""
    from datasets import load_dataset

    rows: list[dict] = []
    for config in configs:
        rows.extend(dict(r) for r in load_dataset(HF_DATASET, config, split=split, revision=revision))
    return rows


def format_prompt(item: MCQItem) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in item.options.items())
    return PROMPT.format(question=item.question, options=opts)


class Backend(Protocol):
    name: str

    def generate(self, prompts: list[str]) -> list[str]: ...


class EchoBackend:
    """Always answers the same letter. A floor for sanity checks, not a model."""

    def __init__(self, letter: str = "A"):
        self.name = f"echo-{letter}"
        self.letter = letter

    def generate(self, prompts: list[str]) -> list[str]:
        return [self.letter for _ in prompts]


class CallableBackend:
    def __init__(self, name: str, fn: Callable[[str], str]):
        self.name, self.fn = name, fn

    def generate(self, prompts: list[str]) -> list[str]:
        return [self.fn(p) for p in prompts]


class VLLMBackend:  # pragma: no cover - needs a GPU
    """Offline vLLM generation. Optional LoRA adapter per run."""

    def __init__(self, model: str, adapter: str | None = None, max_tokens: int = 16,
                 temperature: float = 0.0, **llm_kwargs):
        from vllm import LLM, SamplingParams

        self.name = model + (f"+{adapter}" if adapter else "")
        self.llm = LLM(model=model, enable_lora=adapter is not None, **llm_kwargs)
        self.params = SamplingParams(max_tokens=max_tokens, temperature=temperature)
        self.adapter = adapter

    def generate(self, prompts: list[str]) -> list[str]:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("eval", 1, self.adapter) if self.adapter else None
        msgs = [[{"role": "user", "content": p}] for p in prompts]
        outs = self.llm.chat(msgs, self.params, lora_request=lora)
        return [o.outputs[0].text for o in outs]


class HFBackend:  # pragma: no cover - needs a GPU
    """Plain transformers generation, 4-bit, with an optional PEFT adapter.

    For GPUs where vLLM is not an option (for example a Kaggle T4). Greedy decoding
    with thinking off, so base and adapter runs are directly comparable."""

    def __init__(self, model: str, adapter: str | None = None, max_tokens: int = 16,
                 batch_size: int = 16, load_in_4bit: bool = True):
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig

        from training.train import load_model

        self.name = model + (f"+{adapter}" if adapter else "")
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if bf16 else torch.float16
        kw = {"device_map": "auto", "dtype": dtype}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype)
        self.tok = AutoTokenizer.from_pretrained(adapter or model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = load_model(model, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_tokens, self.batch_size = max_tokens, batch_size

    def generate(self, prompts: list[str]) -> list[str]:
        import torch

        out: list[str] = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = [[{"role": "user", "content": p}] for p in prompts[i:i + self.batch_size]]
            # enable_thinking is ignored by chat templates without a thinking mode.
            enc = self.tok.apply_chat_template(chunk, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True, padding=True, enable_thinking=False)
            enc = enc.to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            n = enc["input_ids"].shape[1]
            out += self.tok.batch_decode(gen[:, n:], skip_special_tokens=True)
        return out


class OpenAICompatBackend:  # pragma: no cover - network
    """Any OpenAI-compatible server, e.g. ``vllm serve`` on a GPU box."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", max_tokens: int = 16):
        import requests

        self.name, self._s = model, requests.Session()
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens = model, max_tokens
        self._s.headers["Authorization"] = f"Bearer {api_key}"

    def generate(self, prompts: list[str]) -> list[str]:
        out = []
        for p in prompts:
            r = self._s.post(self.url, json={"model": self.model, "temperature": 0,
                                             "max_tokens": self.max_tokens,
                                             "messages": [{"role": "user", "content": p}]}, timeout=120)
            r.raise_for_status()
            out.append(r.json()["choices"][0]["message"]["content"])
        return out


@dataclass
class RunReport:
    backend: str
    n: int
    accuracy: float
    unparsed: int
    by_language: dict = field(default_factory=dict)
    by_domain: dict = field(default_factory=dict)
    by_question_type: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def run(items: list[MCQItem], backend: Backend, batch_size: int = 64) -> tuple[RunReport, list[MCQResult]]:
    results: list[MCQResult] = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        outs = backend.generate([format_prompt(it) for it in batch])
        for it, out in zip(batch, outs):
            pred = extract_letter(out, "".join(it.options))
            results.append(MCQResult(id=it.id, predicted=pred, answer=it.answer, correct=pred == it.answer,
                                     language=it.language, domain=it.domain,
                                     question_type=it.question_type, raw_output=out[:500]))
    n = len(results)
    report = RunReport(
        backend=backend.name,
        n=n,
        accuracy=sum(r.correct for r in results) / n if n else 0.0,
        unparsed=sum(r.predicted is None for r in results),
        by_language=grouped_accuracy((r.language, r.correct) for r in results),
        by_domain=grouped_accuracy((r.domain, r.correct) for r in results),
        by_question_type=grouped_accuracy((r.question_type, r.correct) for r in results),
    )
    return report, results
