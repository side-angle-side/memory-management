"""Parallel SOCF evaluation over benchmark samples.

Each worker owns one local CUDA device for embedding/reranking and talks to one
OpenAI-compatible vLLM endpoint for generation. This is intended for running
multiple independent vLLM replicas across GPUs.

Example:
    python3 socf_parallel_eval.py \
      --input data/bench_32k_100.jsonl \
      --output reports/socf_32k_100.json \
      --label 32k \
      --worker cuda:0=http://localhost:8000/v1 \
      --worker cuda:1=http://localhost:8001/v1 \
      --resume
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Set cache dir BEFORE importing SOCF.
_DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache" / "socf_extractions"
os.environ.setdefault("SOCF_EXTRACTION_CACHE_DIR", str(_DEFAULT_CACHE))
_DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)

SOCF_PARENT = Path(__file__).resolve().parent.parent.parent
if str(SOCF_PARENT) not in sys.path:
    sys.path.insert(0, str(SOCF_PARENT))
BENCH_ROOT = Path(__file__).resolve().parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from SOCF.orchestrator import SOCFOrchestrator  # noqa: E402

from socf_eval import build_bundle, build_config, run_sample_with_socf  # noqa: E402
from ulm_benchmark.harness import bucket_name, load_jsonl  # noqa: E402
from ulm_benchmark.schema import Sample  # noqa: E402
from ulm_benchmark.scoring import score_sample_response  # noqa: E402


log = logging.getLogger("socf_parallel")


@dataclass(slots=True)
class WorkerSpec:
    index: int
    local_device: str
    primary_base: str
    heavy_base: str


def parse_worker(raw: str, index: int) -> WorkerSpec:
    """Parse DEVICE=PRIMARY_BASE[,HEAVY_BASE]."""
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f"Invalid worker {raw!r}; expected DEVICE=PRIMARY_BASE[,HEAVY_BASE]"
        )
    device, bases = raw.split("=", 1)
    parts = [part.strip() for part in bases.split(",") if part.strip()]
    if not device.strip() or not parts:
        raise argparse.ArgumentTypeError(
            f"Invalid worker {raw!r}; expected DEVICE=PRIMARY_BASE[,HEAVY_BASE]"
        )
    primary = parts[0]
    heavy = parts[1] if len(parts) > 1 else primary
    return WorkerSpec(index=index, local_device=device.strip(), primary_base=primary, heavy_base=heavy)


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
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(json.loads(line))
    return records


async def run_worker_async(
    *,
    spec: WorkerSpec,
    sample_payloads: list[dict[str, Any]],
    model_name: str,
    shard_path: str,
    resume: bool,
) -> dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-22s  %(levelname)-5s  %(message)s",
        datefmt="%H:%M:%S",
    )
    worker_log = logging.getLogger(f"socf_worker_{spec.index}")

    shard = Path(shard_path)
    shard.parent.mkdir(parents=True, exist_ok=True)
    completed = read_completed_ids(shard) if resume else set()
    if not resume and shard.exists():
        shard.unlink()

    worker_log.info(
        "Loading bundle on %s using primary=%s heavy=%s",
        spec.local_device,
        spec.primary_base,
        spec.heavy_base,
    )
    bundle = build_bundle(
        spec.local_device,
        model_name,
        spec.primary_base,
        spec.heavy_base,
    )
    cfg = build_config(spec.local_device)

    processed = 0
    skipped = 0
    t_start = time.perf_counter()
    with shard.open("a", encoding="utf-8") as handle:
        for raw_sample in sample_payloads:
            sample = Sample.from_dict(raw_sample)
            if sample.id in completed:
                skipped += 1
                continue

            worker_log.info(
                "[%s] sample %s (turns=%d, tokens=%d)",
                spec.local_device,
                sample.id,
                sample.metadata.num_turns,
                sample.metadata.total_tokens,
            )
            orch = SOCFOrchestrator(bundle, config=cfg, quiet=True)
            response = await run_sample_with_socf(orch, sample)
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
            worker_log.info(
                "[%s] %s score=%.3f",
                spec.local_device,
                sample.id,
                result.overall_score,
            )

    return {
        "worker_index": spec.index,
        "device": spec.local_device,
        "processed": processed,
        "skipped": skipped,
        "elapsed_seconds": time.perf_counter() - t_start,
        "shard_path": str(shard),
    }


def run_worker(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(run_worker_async(**kwargs))


def merge_records(label: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    records = sorted(records, key=lambda item: item["sample_id"])
    score_rows = [item["result"] for item in records]
    bucket_totals: dict[str, list[float]] = {}
    per_type_totals: dict[str, list[bool]] = {}

    for item in records:
        score = float(item["result"]["overall_score"])
        bucket_totals.setdefault(item["bucket"], []).append(score)
        for question_score in item["result"]["question_scores"]:
            per_type_totals.setdefault(question_score["answer_type"], []).append(
                bool(question_score["correct"])
            )

    average = (
        sum(float(row["overall_score"]) for row in score_rows) / len(score_rows)
        if score_rows else 0.0
    )
    return {
        "label": label,
        "num_samples": len(score_rows),
        "average_score": average,
        "per_bucket": {
            key: sum(values) / len(values)
            for key, values in sorted(bucket_totals.items())
        },
        "per_question_type": {
            key: sum(values) / len(values)
            for key, values in sorted(per_type_totals.items())
        },
        "results": score_rows,
        "raw_responses": [
            {"sample_id": item["sample_id"], "response": item["raw_response"]}
            for item in records
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SOCF benchmark evaluation in parallel")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--model-name", default="qwen2.5-7b-instruct")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all samples")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--worker",
        action="append",
        required=True,
        help="DEVICE=PRIMARY_BASE[,HEAVY_BASE], for example cuda:1=http://localhost:8001/v1",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-22s  %(levelname)-5s  %(message)s",
        datefmt="%H:%M:%S",
    )

    specs = [parse_worker(raw, idx) for idx, raw in enumerate(args.worker)]
    samples = load_jsonl(args.input)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    sample_payloads = [sample.to_dict() for sample in samples]
    shards = [sample_payloads[idx::len(specs)] for idx in range(len(specs))]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = output.parent / f".{output.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loaded %d samples from %s", len(sample_payloads), args.input)
    log.info("Using %d workers", len(specs))

    t_start = time.perf_counter()
    summaries = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx) as executor:
        futures = []
        for spec, shard_samples in zip(specs, shards):
            shard_path = shard_dir / f"worker_{spec.index:02d}.jsonl"
            futures.append(
                executor.submit(
                    run_worker,
                    spec=spec,
                    sample_payloads=shard_samples,
                    model_name=args.model_name,
                    shard_path=str(shard_path),
                    resume=args.resume,
                )
            )
        for future in as_completed(futures):
            summary = future.result()
            summaries.append(summary)
            log.info("Worker finished: %s", summary)

    records: list[dict[str, Any]] = []
    for spec in specs:
        records.extend(load_shard_records(shard_dir / f"worker_{spec.index:02d}.jsonl"))

    payload = merge_records(args.label, records)
    payload["elapsed_seconds"] = time.perf_counter() - t_start
    payload["worker_summaries"] = sorted(summaries, key=lambda item: item["worker_index"])
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "num_samples": payload["num_samples"],
        "average_score": payload["average_score"],
        "elapsed_seconds": payload["elapsed_seconds"],
        "workers": len(specs),
    }, indent=2))


if __name__ == "__main__":
    main()
