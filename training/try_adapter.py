#!/usr/bin/env python3
"""Load the base model with a trained adapter and answer one prompt.

  python training/try_adapter.py --config training/configs/smoke_t4.yaml \\
      --prompt "Which provision of the BNS corresponds to section 302 of the IPC?"

This only checks that a saved adapter loads and generates. It is not an evaluation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illa.training.prompts import LITIGATION  # noqa: E402
from training.train import load_config, load_model, pick_precision  # noqa: E402


def main() -> None:  # pragma: no cover - needs a GPU
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--base-model")
    ap.add_argument("--adapter-dir", help="defaults to the config's output_dir")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    cfg = load_config(a.config, {"base_model": a.base_model})
    native = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if pick_precision("auto", native) == "bf16" else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = load_model(cfg["base_model"], quantization_config=bnb, device_map="auto", dtype=dtype)
    model = PeftModel.from_pretrained(model, a.adapter_dir or cfg["output_dir"]).eval()

    messages = [{"role": "system", "content": LITIGATION}, {"role": "user", "content": a.prompt}]
    # enable_thinking is ignored by chat templates that do not have a thinking mode.
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True, enable_thinking=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False)
    print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
