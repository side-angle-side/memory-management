#!/usr/bin/env bash
# Multi-GPU SOCF benchmark runner. 7 workers across 8 GPUs:
#   worker 0: cuda:3 (local) + vLLM @ 8000 (GPU 0, pre-existing)
#   workers 1-6: cuda:{1,2,4,5,6,7} (local + vLLM colocated)
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-qwen2.5-7b-instruct}"
LOG_DIR="${LOG_DIR:-logs/socf_100_parallel}"

mkdir -p "$LOG_DIR" reports

WORKERS=(
  "cuda:3=http://127.0.0.1:8000/v1"
  "cuda:1=http://127.0.0.1:8001/v1"
  "cuda:2=http://127.0.0.1:8002/v1"
  "cuda:4=http://127.0.0.1:8003/v1"
  "cuda:5=http://127.0.0.1:8004/v1"
  "cuda:6=http://127.0.0.1:8005/v1"
  "cuda:7=http://127.0.0.1:8006/v1"
)

WORKER_ARGS=()
for w in "${WORKERS[@]}"; do
  WORKER_ARGS+=(--worker "$w")
done

run_one() {
  local label="$1"
  local input="$2"
  local output="$3"
  local log_file="$LOG_DIR/${label}.log"

  echo "[$(date --iso-8601=seconds)] START ${label}" | tee -a "$LOG_DIR/summary.log"
  "$PYTHON_BIN" socf_parallel_eval.py \
    --input "$input" \
    --output "$output" \
    --label "$label" \
    --model-name "$MODEL_NAME" \
    "${WORKER_ARGS[@]}" \
    --resume \
    >"$log_file" 2>&1
  echo "[$(date --iso-8601=seconds)] DONE ${label}" | tee -a "$LOG_DIR/summary.log"
}

run_one "32k_100" "data/bench_32k_100.jsonl" "reports/socf_32k_100.json"
run_one "64k_100" "data/bench_64k_100.jsonl" "reports/socf_64k_100.json"
run_one "128k_100" "data/bench_128k_100.jsonl" "reports/socf_128k_100.json"
