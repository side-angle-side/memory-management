"""Parallel full-context API baseline evaluation.

This is the API-baseline counterpart to socf_parallel_eval.py.  It sends each
benchmark sample's full conversation to OpenAI-compatible vLLM endpoints,
writes per-worker shard records as samples complete, and can resume from those
shards after interruption.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ulm_benchmark.harness import bucket_name, load_jsonl
from ulm_benchmark.runner import OpenAICompatibleConfig, OpenAICompatibleRunner
from ulm_benchmark.schema import Sample
from ulm_benchmark.scoring import score_sample_response


def read_completed_ids(path: Path) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                completed.add(json.loads(line)["sample_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return completed


def load_shard_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def run_worker(
    *,
    worker_index: int,
    base_url: str,
    model: str,
    sample_payloads: list[dict[str, Any]],
    shard_path: str,
    resume: bool,
    timeout_seconds: int,
    max_output_tokens: int,
) -> dict[str, Any]:
    shard = Path(shard_path)
    shard.parent.mkdir(parents=True, exist_ok=True)
    completed = read_completed_ids(shard) if resume else set()
    if not resume and shard.exists():
        shard.unlink()

    runner = OpenAICompatibleRunner(
        OpenAICompatibleConfig(
            base_url=base_url.rstrip("/"),
            api_key=os.environ.get("ULM_API_KEY", "dummy"),
            model=model,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )
    )

    processed = 0
    skipped = 0
    started = time.perf_counter()
    with shard.open("a", encoding="utf-8") as handle:
        for raw_sample in sample_payloads:
            sample = Sample.from_dict(raw_sample)
            if sample.id in completed:
                skipped += 1
                continue
            response = runner.run_sample(sample)
            result = score_sample_response(sample, response)
            record = {
                "sample_id": sample.id,
                "bucket": bucket_name(sample.metadata.total_tokens),
                "result": result.to_dict(),
                "raw_response": response,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            processed += 1
            print(
                json.dumps(
                    {
                        "worker": worker_index,
                        "sample_id": sample.id,
                        "score": result.overall_score,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    return {
        "worker_index": worker_index,
        "base_url": base_url,
        "processed": processed,
        "skipped": skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "shard_path": str(shard),
    }


def merge_records(label: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    records = sorted(records, key=lambda item: item["sample_id"])
    bucket_totals: dict[str, list[float]] = {}
    per_type_totals: dict[str, list[bool]] = {}
    for item in records:
        result = item["result"]
        bucket_totals.setdefault(item["bucket"], []).append(float(result["overall_score"]))
        for question_score in result["question_scores"]:
            per_type_totals.setdefault(question_score["answer_type"], []).append(
                bool(question_score["correct"])
            )
    avg = (
        sum(float(item["result"]["overall_score"]) for item in records) / len(records)
        if records
        else 0.0
    )
    return {
        "label": label,
        "num_samples": len(records),
        "average_score": avg,
        "per_bucket": {k: sum(v) / len(v) for k, v in sorted(bucket_totals.items())},
        "per_question_type": {k: sum(v) / len(v) for k, v in sorted(per_type_totals.items())},
        "results": [item["result"] for item in records],
        "raw_responses": [
            {"sample_id": item["sample_id"], "response": item["raw_response"]}
            for item in records
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-context API baseline in parallel")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="full_context")
    parser.add_argument("--model", default="qwen2.5-7b-instruct")
    parser.add_argument("--base-url", action="append", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    args = parser.parse_args()

    samples = load_jsonl(args.input)
    payloads = [sample.to_dict() for sample in samples]
    shards = [payloads[idx::len(args.base_url)] for idx in range(len(args.base_url))]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = output.parent / f".{output.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(args.base_url), mp_context=ctx) as executor:
        futures = []
        for idx, (base_url, shard_samples) in enumerate(zip(args.base_url, shards)):
            futures.append(
                executor.submit(
                    run_worker,
                    worker_index=idx,
                    base_url=base_url,
                    model=args.model,
                    sample_payloads=shard_samples,
                    shard_path=str(shard_dir / f"worker_{idx:02d}.jsonl"),
                    resume=args.resume,
                    timeout_seconds=args.timeout_seconds,
                    max_output_tokens=args.max_output_tokens,
                )
            )
        for future in as_completed(futures):
            summary = future.result()
            summaries.append(summary)
            print(json.dumps({"worker_done": summary}, ensure_ascii=False), flush=True)

    records: list[dict[str, Any]] = []
    for idx in range(len(args.base_url)):
        records.extend(load_shard_records(shard_dir / f"worker_{idx:02d}.jsonl"))
    result = merge_records(args.label, records)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["worker_summaries"] = sorted(summaries, key=lambda item: item["worker_index"])
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "num_samples": result["num_samples"],
                "average_score": result["average_score"],
                "elapsed_seconds": result["elapsed_seconds"],
                "workers": len(args.base_url),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
