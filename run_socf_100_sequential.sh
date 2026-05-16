#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
LOCAL_DEVICE="${LOCAL_DEVICE:-cuda:3}"
BASE_URL="${BASE_URL:-http://localhost:8000/v1}"
MODEL_NAME="${MODEL_NAME:-qwen2.5-7b-instruct}"
LOG_DIR="${LOG_DIR:-logs/socf_100_sequential}"

mkdir -p "$LOG_DIR" reports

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
    --worker "${LOCAL_DEVICE}=${BASE_URL}" \
    --resume \
    >"$log_file" 2>&1
  echo "[$(date --iso-8601=seconds)] DONE ${label}" | tee -a "$LOG_DIR/summary.log"
}

run_one "32k_100" "data/bench_32k_100.jsonl" "reports/socf_32k_100.json"
run_one "64k_100" "data/bench_64k_100.jsonl" "reports/socf_64k_100.json"
run_one "128k_100" "data/bench_128k_100.jsonl" "reports/socf_128k_100.json"
