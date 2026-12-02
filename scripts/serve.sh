#!/usr/bin/env bash
set -euo pipefail

model_path=${1:?Usage: scripts/serve.sh CHECKPOINT [additional vLLM options]}
shift
served_name=${SERVED_MODEL_NAME:-streamapd-9b}
exec python -m vllm.entrypoints.openai.api_server \
  --model "$model_path" \
  --served-model-name "$served_name" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --generation-config vllm \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32 --max-num-batched-tokens 32768 \
  --logprobs-mode processed_logits \
  --limit-mm-per-prompt '{"image":768,"video":0}' \
  --skip-mm-profiling --mm-processor-cache-gb 8 \
  --chat-template-content-format openai "$@"
