#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUTPUT="data/dev_samples.jsonl"
RUN_TESTS=1
RUN_API=0

NUM_SAMPLES="${NUM_SAMPLES:-3}"
TARGET_TOKENS="${TARGET_TOKENS:-12000}"
NUM_TURNS="${NUM_TURNS:-48}"
NUM_FACTS="${NUM_FACTS:-10}"
NUM_QUESTIONS="${NUM_QUESTIONS:-8}"
DISTRACTOR_DENSITY="${DISTRACTOR_DENSITY:-0.82}"
SEED="${SEED:-7}"

usage() {
  cat <<'EOF'
Usage: ./start.sh [options]

Options:
  --output PATH     Generated dataset path. Default: data/dev_samples.jsonl
  --skip-tests      Skip unittest discovery.
  --api             Also run evaluate-api with .env / ULM_* environment variables.
  -h, --help        Show this help.

Environment overrides:
  PYTHON_BIN, NUM_SAMPLES, TARGET_TOKENS, NUM_TURNS, NUM_FACTS,
  NUM_QUESTIONS, DISTRACTOR_DENSITY, SEED
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --output" >&2
        exit 2
      fi
      OUTPUT="$2"
      shift 2
      ;;
    --skip-tests)
      RUN_TESTS=0
      shift
      ;;
    --api)
      RUN_API=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

echo "==> Checking Python"
"$PYTHON_BIN" - <<'PY'
import sys

version = sys.version_info
if version < (3, 10):
    raise SystemExit(f"Python 3.10+ is required, got {sys.version.split()[0]}")
print(sys.version.split()[0])
PY

mkdir -p "$(dirname "$OUTPUT")" reports

if [[ "$RUN_TESTS" -eq 1 ]]; then
  echo "==> Running tests"
  "$PYTHON_BIN" -m unittest discover -s tests -v
fi

echo "==> Generating dataset: $OUTPUT"
"$PYTHON_BIN" -m ulm_benchmark.cli generate \
  --output "$OUTPUT" \
  --num-samples "$NUM_SAMPLES" \
  --target-tokens "$TARGET_TOKENS" \
  --num-turns "$NUM_TURNS" \
  --num-facts "$NUM_FACTS" \
  --num-questions "$NUM_QUESTIONS" \
  --distractor-density "$DISTRACTOR_DENSITY" \
  --seed "$SEED"

echo "==> Evaluating oracle baseline"
"$PYTHON_BIN" -m ulm_benchmark.cli evaluate \
  --input "$OUTPUT" \
  --baseline oracle \
  --output reports/oracle_dev_eval.json

echo "==> Evaluating tail baseline"
"$PYTHON_BIN" -m ulm_benchmark.cli evaluate \
  --input "$OUTPUT" \
  --baseline tail \
  --output reports/tail_dev_eval.json

if [[ "$RUN_API" -eq 1 ]]; then
  echo "==> Evaluating API runner"
  "$PYTHON_BIN" -m ulm_benchmark.cli evaluate-api \
    --input "$OUTPUT" \
    --output reports/api_dev_eval.json
fi

echo "==> Done"
echo "Dataset: $OUTPUT"
echo "Reports: reports/oracle_dev_eval.json reports/tail_dev_eval.json"
if [[ "$RUN_API" -eq 1 ]]; then
  echo "API report: reports/api_dev_eval.json"
fi
