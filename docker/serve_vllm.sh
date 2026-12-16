#!/usr/bin/env bash
# Start the model server on the GPU machine.
#
# MERGED_MODEL is the base model with the Indian-litigation adapter merged in
# (merge in bf16, then quantise). Task adapters are loaded as LoRA modules and
# chosen per request by name.
#
#   MERGED_MODEL=/models/illa-litigation ADAPTERS=/models/adapters ./docker/serve_vllm.sh
set -euo pipefail

: "${MERGED_MODEL:?path or Hugging Face id of the merged litigation model}"
: "${ADAPTERS:?directory holding the arguments/ and hearing/ adapters}"

exec vllm serve "$MERGED_MODEL" \
  --served-model-name illa-litigation \
  --enable-lora \
  --lora-modules illa-arguments="$ADAPTERS/arguments" illa-hearing="$ADAPTERS/hearing" \
  --max-lora-rank 32 \
  --enable-prefix-caching \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --host 0.0.0.0 --port "${PORT:-8000}"
