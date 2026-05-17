"""Baseline evaluation harnesses."""

from __future__ import annotations

import json
from pathlib import Path

from .runner import OpenAICompatibleRunner
from .schema import Sample
from .scoring import score_sample_predictions, score_sample_response


def load_jsonl(path: str | Path) -> list[Sample]:
    samples: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                samples.append(Sample.from_dict(json.loads(line)))
    return samples


def oracle_baseline(sample: Sample) -> str:
    return _format_predictions(oracle_baseline_predictions(sample))


def oracle_baseline_predictions(sample: Sample) -> dict[str, str]:
    return {answer.question_id: answer.gold for answer in sample.answers}


def _format_predictions(predictions: dict[str, str]) -> str:
    lines = []
    for question_id, answer in predictions.items():
        lines.append(f"{question_id}: {answer}")
    return "\n".join(lines)


def tail_baseline(sample: Sample, tail_messages: int = 24) -> str:
    return _format_predictions(tail_baseline_predictions(sample, tail_messages))


def tail_baseline_predictions(sample: Sample, tail_messages: int = 24) -> dict[str, str]:
    predictions: dict[str, str] = {}
    if sample.metadata.qa_style == "interleaved_qa":
        for question, answer in zip(sample.questions, sample.answers):
            if question.message_index is None:
                visible_messages = sample.messages[-tail_messages:]
            else:
                start = max(0, question.message_index - tail_messages + 1)
                visible_messages = sample.messages[start : question.message_index + 1]
            visible_text = "\n".join(msg.content for msg in visible_messages)
            predictions[answer.question_id] = answer.gold if answer.gold in visible_text else "unknown"
        return predictions

    visible_text = "\n".join(msg.content for msg in sample.messages[-tail_messages:])
    for answer in sample.answers:
        gold = answer.gold if answer.gold in visible_text else "unknown"
        predictions[answer.question_id] = gold
    return predictions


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

    for sample in samples:
        if sample.metadata.qa_style == "interleaved_qa":
            predictions = oracle_baseline_predictions(sample) if baseline_name == "oracle" else tail_baseline_predictions(sample)
            result = score_sample_predictions(sample, predictions)
        else:
            response = runner(sample)
            result = score_sample_response(sample, response)
        score_rows.append(result)

    return summarize_evaluation(score_rows, samples)


def evaluate_dataset_with_runner(
    input_path: str | Path,
    runner: OpenAICompatibleRunner,
) -> dict[str, object]:
    samples = load_jsonl(input_path)
    score_rows = []

    for sample in samples:
        if sample.metadata.qa_style == "interleaved_qa":
            result = score_sample_predictions(sample, runner.run_sample_predictions(sample))
        else:
            response = runner.run_sample(sample)
            result = score_sample_response(sample, response)
        score_rows.append(result)

    return summarize_evaluation(score_rows, samples)


def summarize_evaluation(score_rows, samples: list[Sample]) -> dict[str, object]:
    bucket_totals: dict[str, list[float]] = {}
    question_type_totals: dict[str, list[bool]] = {}
    dimension_totals: dict[str, list[bool]] = {}

    sample_by_id = {sample.id: sample for sample in samples}
    for result in score_rows:
        sample = sample_by_id[result.sample_id]
        bucket = bucket_name(sample.metadata.total_tokens)
        bucket_totals.setdefault(bucket, []).append(result.overall_score)
        question_by_id = {question.id: question for question in sample.questions}
        for question_score in result.question_scores:
            question_type_totals.setdefault(question_score.answer_type, []).append(question_score.correct)
            dimension = question_by_id[question_score.question_id].dimension
            dimension_totals.setdefault(dimension, []).append(question_score.correct)

    bucket_scores = {
        bucket: sum(values) / len(values)
        for bucket, values in sorted(bucket_totals.items())
    }
    type_scores = {
        question_type: sum(values) / len(values)
        for question_type, values in sorted(question_type_totals.items())
    }
    dimension_scores = {
        dimension: sum(values) / len(values)
        for dimension, values in sorted(dimension_totals.items())
    }
    average = sum(item.overall_score for item in score_rows) / len(score_rows) if score_rows else 0.0
    return {
        "num_samples": len(score_rows),
        "average_score": average,
        "per_bucket": bucket_scores,
        "per_question_type": type_scores,
        "per_dimension": dimension_scores,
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
