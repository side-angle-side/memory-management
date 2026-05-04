"""Baseline evaluation harnesses."""

from __future__ import annotations

import json
from pathlib import Path

from .runner import OpenAICompatibleRunner
from .schema import Sample
from .scoring import score_sample_response


def load_jsonl(path: str | Path) -> list[Sample]:
    samples: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                samples.append(Sample.from_dict(json.loads(line)))
    return samples


def oracle_baseline(sample: Sample) -> str:
    lines = []
    for answer in sample.answers:
        lines.append(f"{answer.question_id}: {answer.gold}")
    return "\n".join(lines)


def tail_baseline(sample: Sample, tail_messages: int = 24) -> str:
    visible_text = "\n".join(msg.content for msg in sample.messages[-tail_messages:])
    lines = []
    for answer in sample.answers:
        gold = answer.gold if answer.gold in visible_text else "unknown"
        lines.append(f"{answer.question_id}: {gold}")
    return "\n".join(lines)


def evaluate_dataset(
    input_path: str | Path,
    baseline_name: str = "oracle",
) -> dict[str, object]:
    samples = load_jsonl(input_path)
    baseline_map = {
        "oracle": oracle_baseline,
        "tail": tail_baseline,
    }
    if baseline_name not in baseline_map:
        raise ValueError(f"Unsupported baseline: {baseline_name}")

    runner = baseline_map[baseline_name]
    score_rows = []
    bucket_totals: dict[str, list[float]] = {}
    question_type_totals: dict[str, list[bool]] = {}

    for sample in samples:
        response = runner(sample)
        result = score_sample_response(sample, response)
        score_rows.append(result)

        bucket = bucket_name(sample.metadata.total_tokens)
        bucket_totals.setdefault(bucket, []).append(result.overall_score)
        for question_score in result.question_scores:
            question_type_totals.setdefault(question_score.answer_type, []).append(question_score.correct)

    bucket_scores = {
        bucket: sum(values) / len(values)
        for bucket, values in sorted(bucket_totals.items())
    }
    type_scores = {
        question_type: sum(values) / len(values)
        for question_type, values in sorted(question_type_totals.items())
    }
    average = sum(item.overall_score for item in score_rows) / len(score_rows) if score_rows else 0.0

    return {
        "num_samples": len(score_rows),
        "average_score": average,
        "per_bucket": bucket_scores,
        "per_question_type": type_scores,
        "results": [row.to_dict() for row in score_rows],
    }


def evaluate_dataset_with_runner(
    input_path: str | Path,
    runner: OpenAICompatibleRunner,
) -> dict[str, object]:
    samples = load_jsonl(input_path)
    score_rows = []
    bucket_totals: dict[str, list[float]] = {}
    question_type_totals: dict[str, list[bool]] = {}

    for sample in samples:
        response = runner.run_sample(sample)
        result = score_sample_response(sample, response)
        score_rows.append(result)

        bucket = bucket_name(sample.metadata.total_tokens)
        bucket_totals.setdefault(bucket, []).append(result.overall_score)
        for question_score in result.question_scores:
            question_type_totals.setdefault(question_score.answer_type, []).append(question_score.correct)

    bucket_scores = {
        bucket: sum(values) / len(values)
        for bucket, values in sorted(bucket_totals.items())
    }
    type_scores = {
        question_type: sum(values) / len(values)
        for question_type, values in sorted(question_type_totals.items())
    }
    average = sum(item.overall_score for item in score_rows) / len(score_rows) if score_rows else 0.0
    return {
        "num_samples": len(score_rows),
        "average_score": average,
        "per_bucket": bucket_scores,
        "per_question_type": type_scores,
        "results": [row.to_dict() for row in score_rows],
    }


def bucket_name(total_tokens: int) -> str:
    if total_tokens < 128_000:
        return "<128k"
    if total_tokens < 512_000:
        return "128k-512k"
    if total_tokens < 1_000_000:
        return "512k-1m"
    if total_tokens < 2_000_000:
        return "1m-2m"
    return "2m+"
