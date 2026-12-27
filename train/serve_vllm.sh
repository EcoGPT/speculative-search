#!/usr/bin/env bash
# Serve the search SLM with vLLM behind an OpenAI-compatible API on :8000.
#
#   ./train/serve_vllm.sh                      # base model, zero-shot (try it out)
#   ADAPTER=out/adapter ./train/serve_vllm.sh  # base model + your LoRA adapter
#
# Then: curl http://127.0.0.1:8000/v1/models
#
# What each flag is for is in docs/serving.md. The short version: the context is
# capped at 1024 tokens because the input is bounded, prefix caching makes the
# system prompt free after the first request, and the adapter is served under
# the name "search-slm" so clients never change when you swap checkpoints.
set -euo pipefail

BASE="${BASE:-Qwen/Qwen3.5-4B}"
ADAPTER="${ADAPTER:-}"
PORT="${PORT:-8000}"
NAME="${NAME:-search-slm}"

args=(
  "$BASE"
  --port "$PORT"
  --max-model-len 1024
  --enable-prefix-caching
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.30}"
)

if [[ -n "$ADAPTER" ]]; then
  args+=(--enable-lora --lora-modules "$NAME=$ADAPTER")
else
  args+=(--served-model-name "$NAME")
fi

# Optional extras, e.g. EXTRA_ARGS="--quantization fp8" on a GPU that supports it.
# shellcheck disable=SC2206
args+=(${EXTRA_ARGS:-})

exec vllm serve "${args[@]}"
