"""Evaluate the SOCF orchestrator on the ULM benchmark.

Usage:
    cd memory-management
    python3 socf_eval.py --input data/dev_samples.jsonl \
        --output reports/socf_dev_eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

# Redirect SOCF's extraction cache to a writable directory BEFORE importing it.
_DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache" / "socf_extractions"
os.environ.setdefault("SOCF_EXTRACTION_CACHE_DIR", str(_DEFAULT_CACHE))
_DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch

# ── Path setup: make the SOCF package importable as `SOCF` ────────────
SOCF_PARENT = Path(__file__).resolve().parent.parent.parent  # …/lvzongwei
if str(SOCF_PARENT) not in sys.path:
    sys.path.insert(0, str(SOCF_PARENT))

# Ensure the ulm_benchmark is importable from this script's directory
BENCH_ROOT = Path(__file__).resolve().parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from SOCF.config import FullConfig, LoggingConfig, ModelConfig, SOCFConfig, load_config  # noqa: E402
from SOCF.models_loader import (  # noqa: E402
    EmbeddingModel,
    ModelBundle,
    VLLMGeneratorModel,
)
from SOCF.orchestrator import SOCFOrchestrator  # noqa: E402

from ulm_benchmark.harness import bucket_name, load_jsonl  # noqa: E402
from ulm_benchmark.scoring import score_sample_response  # noqa: E402


log = logging.getLogger("socf_eval")


# ─────────────────────────────────────────────────────────────────────
#  Tiny XLM-Roberta reranker shim
#
#  SOCF ships with a Gemma-based RerankerModel that extracts Yes/No
#  logits. The available checkpoint is bge-reranker-v2-m3 (XLM-Roberta
#  sequence-classifier), so we provide a minimal drop-in with the same
#  `.predict(pairs) -> list[float]` interface.
# ─────────────────────────────────────────────────────────────────────
class XLMRobertaReranker:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:3",
        max_length: int = 512,
        batch_size: int = 32,
    ) -> None:
        log.info("Loading XLM-Roberta reranker: %s → %s", model_path, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_path, torch_dtype=torch.float16
            )
            .to(device)
            .eval()
        )
        self.device = device
        self.max_length = max_length
        self._batch_size = batch_size
        self._lock = threading.Lock()

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        if not pairs:
            return scores
        bs = self._batch_size
        with self._lock:
            for start in range(0, len(pairs), bs):
                batch = pairs[start : start + bs]
                with torch.no_grad():
                    inputs = self.tokenizer(
                        [q for q, _ in batch],
                        [p for _, p in batch],
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    logits = self.model(**inputs).logits
                    scores.extend(logits.view(-1).cpu().float().tolist())
        return scores


# ─────────────────────────────────────────────────────────────────────
#  Build a ModelBundle wired to the locally-running vLLM
# ─────────────────────────────────────────────────────────────────────
def build_bundle(
    local_device: str,
    vllm_model_name: str,
    primary_base: str,
    heavy_base: str,
) -> ModelBundle:
    embedder = EmbeddingModel(
        model_path="/home/jovyan/zhaoguangxiang-data-zzzc/model/BAAI/bge-m3",
        device=local_device,
        fp16=True,
    )
    reranker = XLMRobertaReranker(
        model_path="/home/jovyan/zhaoguangxiang-data-zzzc/model/BAAI/bge-reranker-v2-m3",
        device=local_device,
        max_length=512,
        batch_size=16,
    )
    primary = VLLMGeneratorModel(
        api_base=primary_base,
        api_key="EMPTY",
        model_name=vllm_model_name,
        max_tokens=2048,
        temperature=0.0,
        top_p=1.0,
    )
    heavy = VLLMGeneratorModel(
        api_base=heavy_base,
        api_key="EMPTY",
        model_name=vllm_model_name,
        max_tokens=4096,
        temperature=0.0,
        top_p=1.0,
    )
    return ModelBundle(
        embedder=embedder,
        reranker=reranker,  # type: ignore[arg-type]
        generator=primary,
        auxiliary=None,
        light_auxiliary=None,
        heavy_auxiliary=heavy,
    )


def build_config(local_device: str) -> SOCFConfig:
    # Tuned for bge-reranker-v2-m3 (XLM-Roberta) logit scale: positive
    # logits ≈ relevant. The gemma reranker's default threshold of 8.0
    # is too strict here.
    return SOCFConfig(
        prompt_config_path="",
        system_prompt="You are a helpful and logical assistant.",
        faiss_top_k=20,
        embedding_dim=1024,
        faiss_device=local_device,
        rerank_threshold=0.0,
        kw_penalty=0.0,
        kw_base_bonus=1.0,
        kw_incremental_bonus=0.5,
        kw_noise_threshold=0.40,
        recency_max_bonus=1.0,
        max_path_tokens=8000,
        raw_tail_count=4,
        tiktoken_model="gpt-4o",
        supplemental_evidence_max_nodes=5,
        supplemental_evidence_max_tokens=2048,
        summary_max_tokens=1024,
        fact_extraction_max_tokens=2048,
        fact_top_k=12,
        fact_retrieval_threshold=0.3,
        enable_temporal_filter=False,  # benchmark turns lack real timestamps
        enable_key_expansion=True,
    )


def build_bundle_from_model_config(
    mcfg: ModelConfig,
    local_device: str | None = None,
) -> ModelBundle:
    device = local_device or mcfg.embedding_device
    embedder = EmbeddingModel(
        model_path=mcfg.embedding_path,
        device=device,
        fp16=mcfg.embedding_fp16,
    )
    reranker = XLMRobertaReranker(
        model_path=mcfg.reranker_path,
        device=local_device or mcfg.reranker_device,
        max_length=mcfg.reranker_max_length,
        batch_size=mcfg.reranker_batch_size,
    )
    primary = VLLMGeneratorModel(
        api_base=mcfg.generator_api_base,
        api_key=mcfg.generator_api_key,
        model_name=mcfg.generator_model_name,
        max_tokens=mcfg.generator_max_tokens,
        temperature=mcfg.generator_temperature,
        top_p=mcfg.generator_top_p,
    )
    heavy = None
    if mcfg.heavy_auxiliary_enabled:
        heavy = VLLMGeneratorModel(
            api_base=mcfg.heavy_auxiliary_api_base,
            api_key=mcfg.heavy_auxiliary_api_key,
            model_name=mcfg.heavy_auxiliary_model_name,
            max_tokens=mcfg.heavy_auxiliary_max_tokens,
            temperature=mcfg.heavy_auxiliary_temperature,
            top_p=mcfg.heavy_auxiliary_top_p,
        )
    return ModelBundle(
        embedder=embedder,
        reranker=reranker,  # type: ignore[arg-type]
        generator=primary,
        auxiliary=None,
        light_auxiliary=None,
        heavy_auxiliary=heavy,
    )


# ─────────────────────────────────────────────────────────────────────
#  Per-sample SOCF pipeline
# ─────────────────────────────────────────────────────────────────────
async def run_sample_with_socf(
    orch: SOCFOrchestrator,
    sample,
    eval_directive: str | None = None,
) -> str:
    # Feed only user turns; let SOCF generate its own assistant replies.
    # The benchmark places the gold facts inside user turns, so this is
    # sufficient. The final user message contains the question list.
    user_turns = [m for m in sample.messages if m.role == "user"]
    if not user_turns:
        return ""

    history_turns = user_turns[:-1]
    final_turn = user_turns[-1]

    t0 = time.perf_counter()
    for i, msg in enumerate(history_turns):
        await orch.handle_query(msg.content, eval_directive=eval_directive)
        if (i + 1) % 5 == 0:
            log.info(
                "  [sample=%s] processed %d/%d history turns (%.1fs elapsed)",
                sample.id, i + 1, len(history_turns), time.perf_counter() - t0,
            )

    final_directive = (
        "Return your answer as one line per question in the exact format "
        "`question_id: answer`. Do not add explanations or extra text."
    )
    result = await orch.handle_query(final_turn.content, eval_directive=final_directive)
    log.info(
        "  [sample=%s] DONE in %.1fs — final response %d chars",
        sample.id, time.perf_counter() - t0, len(result.response),
    )
    return result.response


# ─────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────
async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--local-device", default="cuda:3")
    parser.add_argument("--model-name", default="qwen2.5-7b-instruct")
    parser.add_argument("--primary-base", default="http://localhost:8000/v1")
    parser.add_argument("--heavy-base", default="http://localhost:8000/v1")
    parser.add_argument("--config", default="",
                        help="Optional SOCF YAML config. If set, use its algorithm/model settings.")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="0 = all samples")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s  %(name)-22s  %(levelname)-5s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log.setLevel(logging.INFO)
    logging.getLogger("SOCF.orchestrator").setLevel(logging.WARNING)
    logging.getLogger("SOCF.router").setLevel(logging.WARNING)

    if args.config:
        full_cfg = load_config(args.config)
        log.info("Building SOCF model bundle from config %s (local_device=%s)",
                 args.config, args.local_device)
        bundle = build_bundle_from_model_config(full_cfg.models, args.local_device)
        cfg = full_cfg.socf
    else:
        log.info("Building SOCF model bundle (device=%s, model=%s, primary=%s, heavy=%s)",
                 args.local_device, args.model_name,
                 args.primary_base, args.heavy_base)
        bundle = build_bundle(
            args.local_device, args.model_name,
            args.primary_base, args.heavy_base,
        )
        cfg = build_config(args.local_device)

    samples = load_jsonl(args.input)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    log.info("Loaded %d samples from %s", len(samples), args.input)

    score_rows = []
    bucket_totals: dict[str, list[float]] = {}
    per_type_totals: dict[str, list[bool]] = {}
    raw_responses: list[dict] = []

    for sample in samples:
        log.info("=== Running sample %s (turns=%d, tokens=%d) ===",
                 sample.id, sample.metadata.num_turns,
                 sample.metadata.total_tokens)
        # Fresh forest per sample
        orch = SOCFOrchestrator(bundle, config=cfg, quiet=True)
        response = await run_sample_with_socf(orch, sample)
        result = score_sample_response(sample, response)
        score_rows.append(result)
        raw_responses.append({"sample_id": sample.id, "response": response})

        bucket = bucket_name(sample.metadata.total_tokens)
        bucket_totals.setdefault(bucket, []).append(result.overall_score)
        for qs in result.question_scores:
            per_type_totals.setdefault(qs.answer_type, []).append(qs.correct)
        log.info("    score for %s : %.3f", sample.id, result.overall_score)

    bucket_scores = {
        k: sum(v) / len(v) for k, v in sorted(bucket_totals.items())
    }
    type_scores = {
        k: sum(v) / len(v) for k, v in sorted(per_type_totals.items())
    }
    average = (
        sum(r.overall_score for r in score_rows) / len(score_rows)
        if score_rows else 0.0
    )

    payload = {
        "num_samples": len(score_rows),
        "average_score": average,
        "per_bucket": bucket_scores,
        "per_question_type": type_scores,
        "results": [r.to_dict() for r in score_rows],
        "raw_responses": raw_responses,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(json.dumps({
        "num_samples": payload["num_samples"],
        "average_score": payload["average_score"],
        "per_bucket": payload["per_bucket"],
        "per_question_type": payload["per_question_type"],
        "output": str(out),
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
