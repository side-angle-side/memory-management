"""Automatic scoring for benchmark responses."""

from __future__ import annotations

import re
from typing import Iterable

from .schema import QuestionScore, Sample, ScoreResult

PUNCT_RE = re.compile(r"[^\w\s]")
SPACE_RE = re.compile(r"\s+")


def normalize_answer(text: str, answer_type: str | None = None) -> str:
    value = (text or "").strip()
    value = value.casefold()
    value = PUNCT_RE.sub(" ", value)
    value = SPACE_RE.sub(" ", value).strip()
    if answer_type == "anniversary_date":
        month_aliases = {
            "jan": "january", "feb": "february", "mar": "march", "apr": "april",
            "jun": "june", "jul": "july", "aug": "august", "sep": "september",
            "sept": "september", "oct": "october", "nov": "november", "dec": "december",
        }
        parts = value.split()
        value = " ".join(month_aliases.get(part, part) for part in parts)
    return value


def parse_predictions(response_text: str) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for raw_line in response_text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        question_id, answer = line.split(":", 1)
        question_id = question_id.strip()
        answer = answer.strip()
        if question_id:
            predictions[question_id] = answer
    return predictions


def score_sample_response(sample: Sample, response_text: str) -> ScoreResult:
    return score_sample_predictions(sample, parse_predictions(response_text))


def score_sample_predictions(sample: Sample, predictions: dict[str, str]) -> ScoreResult:
    gold_by_id = {answer.question_id: answer.gold for answer in sample.answers}
    question_by_id = {question.id: question for question in sample.questions}

    results: list[QuestionScore] = []
    errors: list[str] = []
    for question in sample.questions:
        gold = gold_by_id[question.id]
        prediction = predictions.get(question.id, "")
        norm_gold = normalize_answer(gold, question.answer_type)
        norm_pred = normalize_answer(prediction, question.answer_type)
        correct = bool(prediction) and norm_gold == norm_pred
        if not prediction:
            errors.append(f"Missing answer for {question.id}")
        results.append(
            QuestionScore(
                question_id=question.id,
                prompt=question.prompt,
                gold=gold,
                prediction=prediction,
                normalized_gold=norm_gold,
                normalized_prediction=norm_pred,
                correct=correct,
                answer_type=question.answer_type,
            )
        )

    overall = 0.0 if not results else sum(item.correct for item in results) / len(results)
    normalized_prediction = {
        question_id: normalize_answer(answer, question_by_id[question_id].answer_type)
        for question_id, answer in predictions.items()
        if question_id in question_by_id
    }
    return ScoreResult(
        sample_id=sample.id,
        overall_score=overall,
        question_scores=results,
        normalized_prediction=normalized_prediction,
        errors=errors,
    )


def summarize_scores(results: Iterable[ScoreResult]) -> dict[str, object]:
    result_list = list(results)
    if not result_list:
        return {"num_samples": 0, "average_score": 0.0, "per_bucket": {}}

    average_score = sum(item.overall_score for item in result_list) / len(result_list)
    return {
        "num_samples": len(result_list),
        "average_score": average_score,
    }
