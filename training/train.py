#!/usr/bin/env python3
"""QLoRA trainer for ILLA adapters.

  python training/train.py --config training/configs/qwen35_9b_litigation.yaml --dry-run
  python training/train.py --config training/configs/qwen35_9b_litigation.yaml

The data is chat-format JSONL (see illa/training/schema.py). The tokenizer's own
chat template is applied and the loss is computed on assistant turns only.
``--dry-run`` checks the config and the data without a GPU or the model.
The run directory gets the resolved config and the data report, so every
adapter can be traced to the exact data and settings that produced it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.training.schema import ADAPTER_FOR_TASK, read_examples  # noqa: E402

REQUIRED = ["adapter", "base_model", "data_dir", "output_dir", "lora", "train"]


def load_config(path: Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing config keys {missing}")
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if cfg["adapter"] not in set(ADAPTER_FOR_TASK.values()):
        raise ValueError(f"unknown adapter {cfg['adapter']!r}")
    return cfg


def check_data(cfg: dict) -> dict:
    """Validate the training files and return simple statistics."""
    data_dir = Path(cfg["data_dir"])
    train_path, val_path = data_dir / "train.jsonl", data_dir / "validation.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} not found. Run scripts/build_training_data.py first.")
    train = read_examples(train_path)
    val = read_examples(val_path) if val_path.exists() else []
    wrong = [e.id for e in train + val if e.adapter != cfg["adapter"]]
    if wrong:
        raise ValueError(f"{len(wrong)} examples belong to another adapter, e.g. {wrong[:3]}")
    leak = {e.group for e in train} & {e.group for e in val}
    if leak:
        raise ValueError(f"{len(leak)} groups appear in both train and validation, e.g. {sorted(leak)[:3]}")
    if not train:
        raise ValueError("training file is empty")
    chars = sorted(len(e.text) for e in train)
    tasks: dict[str, int] = {}
    for e in train:
        tasks[e.task] = tasks.get(e.task, 0) + 1
    return {"train": len(train), "validation": len(val), "tasks": tasks,
            "median_chars": chars[len(chars) // 2], "max_chars": chars[-1]}


def train(cfg: dict) -> None:  # pragma: no cover - needs a GPU
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    q, lo, tr = cfg.get("quantization", {}), cfg["lora"], cfg["train"]
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=q.get("load_in_4bit", True),
        bnb_4bit_quant_type=q.get("quant_type", "nf4"),
        bnb_4bit_use_double_quant=q.get("double_quant", True),
        bnb_4bit_compute_dtype=getattr(torch, q.get("compute_dtype", "bfloat16")),
    )
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tr.get("gradient_checkpointing", True))

    files = {"train": str(Path(cfg["data_dir"]) / "train.jsonl")}
    val_path = Path(cfg["data_dir"]) / "validation.jsonl"
    if val_path.exists() and val_path.stat().st_size:
        files["validation"] = str(val_path)
    ds = load_dataset("json", data_files=files).select_columns(["messages"])

    args = SFTConfig(
        output_dir=cfg["output_dir"],
        max_length=cfg.get("max_seq_length", 8192),
        assistant_only_loss=cfg.get("assistant_only_loss", True),
        num_train_epochs=tr["epochs"],
        learning_rate=float(tr["learning_rate"]),
        lr_scheduler_type=tr.get("lr_scheduler", "cosine"),
        warmup_ratio=tr.get("warmup_ratio", 0.03),
        per_device_train_batch_size=tr.get("batch_size", 1),
        per_device_eval_batch_size=tr.get("batch_size", 1),
        gradient_accumulation_steps=tr.get("grad_accum", 16),
        weight_decay=tr.get("weight_decay", 0.0),
        max_grad_norm=tr.get("max_grad_norm", 1.0),
        logging_steps=tr.get("logging_steps", 10),
        eval_strategy="steps" if "validation" in files else "no",
        eval_steps=tr.get("eval_steps", 200),
        save_steps=tr.get("save_steps", 200),
        save_total_limit=tr.get("save_total_limit", 3),
        seed=tr.get("seed", 13),
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
    )
    peft_cfg = LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo.get("dropout", 0.05),
                          target_modules=lo["target_modules"], bias="none", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds["train"],
                         eval_dataset=ds.get("validation"), peft_config=peft_cfg, processing_class=tok)
    trainer.train(resume_from_checkpoint=cfg.get("resume"))
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data-dir")
    ap.add_argument("--output-dir")
    ap.add_argument("--base-model")
    ap.add_argument("--resume")
    ap.add_argument("--dry-run", action="store_true", help="validate config and data only")
    a = ap.parse_args()
    cfg = load_config(a.config, {"data_dir": a.data_dir, "output_dir": a.output_dir,
                                 "base_model": a.base_model, "resume": a.resume})
    stats = check_data(cfg)
    print(json.dumps({"config": cfg, "data": stats}, indent=2, default=str))
    if a.dry_run:
        print("Dry run OK: config and data are valid.")
        return
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({"config": cfg, "data": stats}, indent=2, default=str))
    report = Path(cfg["data_dir"]) / "report.json"
    if report.exists():
        shutil.copy(report, out / "data_report.json")
    train(cfg)


if __name__ == "__main__":
    main()
