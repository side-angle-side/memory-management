"""Run a command and save vLLM Prometheus metric deltas.

Example:
    python3 measure_vllm_metrics.py \
      --metrics-url http://127.0.0.1:8000/metrics \
      --output reports/metrics/foo.json \
      -- python3 rolling_api_eval.py ...
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path


SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[-+0-9.eE]+)$"
)

COUNTERS = {
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:gpu_prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_hits_total",
    "vllm:time_to_first_token_seconds_count",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_per_output_token_seconds_count",
    "vllm:time_per_output_token_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:request_queue_time_seconds_count",
    "vllm:request_queue_time_seconds_sum",
}


def parse_labels(raw: str | None) -> tuple[tuple[str, str], ...]:
    if not raw:
        return ()
    labels: list[tuple[str, str]] = []
    for chunk in raw.split(","):
        if "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        labels.append((key.strip(), value.strip().strip('"')))
    return tuple(sorted(labels))


def scrape(url: str) -> tuple[str, dict[str, float]]:
    with urllib.request.urlopen(url, timeout=30) as response:
        text = response.read().decode("utf-8")
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = SAMPLE_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        if name not in COUNTERS:
            continue
        labels = parse_labels(match.group("labels"))
        key = name
        if labels:
            label_text = ",".join(f"{k}={v}" for k, v in labels)
            key = f"{name}{{{label_text}}}"
        metrics[key] = float(match.group("value"))
    return text, metrics


def summarize(delta: dict[str, float], wall_seconds: float) -> dict[str, float]:
    def sum_metric(prefix: str) -> float:
        return sum(value for key, value in delta.items() if key.startswith(prefix))

    prompt_tokens = sum_metric("vllm:prompt_tokens_total")
    generation_tokens = sum_metric("vllm:generation_tokens_total")
    successful_requests = sum_metric("vllm:request_success_total")
    prefix_queries = sum_metric("vllm:gpu_prefix_cache_queries_total")
    prefix_hits = sum_metric("vllm:gpu_prefix_cache_hits_total")
    ttft_count = sum_metric("vllm:time_to_first_token_seconds_count")
    ttft_sum = sum_metric("vllm:time_to_first_token_seconds_sum")
    tpot_count = sum_metric("vllm:time_per_output_token_seconds_count")
    tpot_sum = sum_metric("vllm:time_per_output_token_seconds_sum")
    e2e_count = sum_metric("vllm:e2e_request_latency_seconds_count")
    e2e_sum = sum_metric("vllm:e2e_request_latency_seconds_sum")
    queue_count = sum_metric("vllm:request_queue_time_seconds_count")
    queue_sum = sum_metric("vllm:request_queue_time_seconds_sum")

    return {
        "wall_seconds": wall_seconds,
        "successful_requests": successful_requests,
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "total_tokens": prompt_tokens + generation_tokens,
        "prompt_tokens_per_second_wall": prompt_tokens / wall_seconds if wall_seconds else 0.0,
        "generation_tokens_per_second_wall": generation_tokens / wall_seconds if wall_seconds else 0.0,
        "total_tokens_per_second_wall": (prompt_tokens + generation_tokens) / wall_seconds if wall_seconds else 0.0,
        "requests_per_second_wall": successful_requests / wall_seconds if wall_seconds else 0.0,
        "prefix_cache_queries": prefix_queries,
        "prefix_cache_hits": prefix_hits,
        "prefix_cache_hit_rate": prefix_hits / prefix_queries if prefix_queries else 0.0,
        "avg_time_to_first_token_seconds": ttft_sum / ttft_count if ttft_count else 0.0,
        "avg_time_per_output_token_seconds": tpot_sum / tpot_count if tpot_count else 0.0,
        "avg_e2e_request_latency_seconds": e2e_sum / e2e_count if e2e_count else 0.0,
        "avg_queue_time_seconds": queue_sum / queue_count if queue_count else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cwd", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("missing command after --")

    start_text, start_metrics = scrape(args.metrics_url)
    t0 = time.perf_counter()
    completed = subprocess.run(command, cwd=args.cwd, text=True, capture_output=True)
    wall_seconds = time.perf_counter() - t0
    end_text, end_metrics = scrape(args.metrics_url)

    keys = sorted(set(start_metrics) | set(end_metrics))
    delta = {key: end_metrics.get(key, 0.0) - start_metrics.get(key, 0.0) for key in keys}
    payload = {
        "command": command,
        "returncode": completed.returncode,
        "summary": summarize(delta, wall_seconds),
        "delta": delta,
        "start_metrics": start_metrics,
        "end_metrics": end_metrics,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "raw_metrics": {
            "start": start_text,
            "end": end_text,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), **payload["summary"]}, indent=2))
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
