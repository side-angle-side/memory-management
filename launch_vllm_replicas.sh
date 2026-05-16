#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODEL_PATH="${MODEL_PATH:-/home/jovyan/zhaoguangxiang-data-zzzc/model/qwen/Qwen2.5-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-7b-instruct}"
HOST="${HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-8000}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.78}"
LOG_DIR="${LOG_DIR:-logs/vllm_replicas}"
VLLM_BIN="${VLLM_BIN:-vllm}"

mkdir -p "$LOG_DIR"

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
for offset in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$offset]}"
  port=$((BASE_PORT + offset))
  log_file="$LOG_DIR/gpu_${gpu}_port_${port}.log"

  if lsof -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $port already listening; skipping gpu $gpu"
    continue
  fi

  echo "starting vLLM on gpu $gpu port $port -> $log_file"
  setsid env CUDA_VISIBLE_DEVICES="$gpu" "$VLLM_BIN" serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host "$HOST" \
    --port "$port" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    >"$log_file" 2>&1 < /dev/null &
done

echo "done"
