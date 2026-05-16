"""Run SOCF over multiple benchmark scales without reloading models.

Usage:
    python3 socf_multi_eval.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

# Set cache dir BEFORE importing SOCF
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
from ulm_benchmark.scoring import score_sample_response  # noqa: E402


log = logging.getLogger("socf_multi")


JOBS = [
    ("32k",  "data/bench_32k.jsonl",  "reports/socf_32k.json"),
    ("64k",  "data/bench_64k.jsonl",  "reports/socf_64k.json"),
    ("128k", "data/bench_128k.jsonl", "reports/socf_128k.json"),
]


async def run_one(orch_factory, bundle, cfg, label, input_path, output_path):
    samples = load_jsonl(input_path)
    score_rows = []
    raw_responses = []
    per_type: dict[str, list[bool]] = {}
    per_bucket: dict[str, list[float]] = {}
    t_start = time.perf_counter()

    for sample in samples:
        log.info("=" * 80)
        log.info("[%s] sample %s (turns=%d, tokens=%d)",
                 label, sample.id, sample.metadata.num_turns,
                 sample.metadata.total_tokens)
        log.info("=" * 80)

        orch = SOCFOrchestrator(bundle, config=cfg, quiet=True)
        response = await run_sample_with_socf(orch, sample)
        result = score_sample_response(sample, response)
        score_rows.append(result)
        raw_responses.append({"sample_id": sample.id, "response": response})

        bucket = bucket_name(sample.metadata.total_tokens)
        per_bucket.setdefault(bucket, []).append(result.overall_score)
        for qs in result.question_scores:
            per_type.setdefault(qs.answer_type, []).append(qs.correct)
        log.info("[%s] %s SCORE=%.3f", label, sample.id, result.overall_score)

    elapsed = time.perf_counter() - t_start
    avg = (
        sum(r.overall_score for r in score_rows) / len(score_rows)
        if score_rows else 0.0
    )
    payload = {
        "label": label,
        "elapsed_seconds": elapsed,
        "num_samples": len(score_rows),
        "average_score": avg,
        "per_bucket": {k: sum(v) / len(v) for k, v in per_bucket.items()},
        "per_question_type": {k: sum(v) / len(v) for k, v in per_type.items()},
        "results": [r.to_dict() for r in score_rows],
        "raw_responses": raw_responses,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("[%s] DONE in %.0fs — avg=%.3f → %s",
             label, elapsed, avg, output_path)
    return payload


async def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s  %(name)-22s  %(levelname)-5s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log.setLevel(logging.INFO)
    logging.getLogger("socf_eval").setLevel(logging.INFO)

    log.info("Loading SOCF model bundle once for all scales …")
    bundle = build_bundle(
        local_device="cuda:3",
        vllm_model_name="qwen2.5-7b-instruct",
        primary_base="http://localhost:8000/v1",
        heavy_base="http://localhost:8000/v1",
    )
    cfg = build_config("cuda:3")

    summary = []
    for label, in_path, out_path in JOBS:
        log.info("######## STARTING %s ########", label)
        payload = await run_one(None, bundle, cfg, label, in_path, out_path)
        summary.append({
            "label": label,
            "average_score": payload["average_score"],
            "elapsed_seconds": payload["elapsed_seconds"],
            "num_samples": payload["num_samples"],
        })
        print(json.dumps(summary[-1], indent=2))

    print("\n=== ALL DONE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
