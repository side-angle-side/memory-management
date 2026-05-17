"""Shared benchmark schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Message:
    role: str
    content: str


@dataclass(slots=True)
class GoldFact:
    fact_id: str
    fact_type: str
    key: str
    value: str
    prompt_fragment: str
    turn_index: int


@dataclass(slots=True)
class Question:
    id: str
    prompt: str
    answer_type: str
    fact_ids: list[str]
    dimension: str = "D1"
    message_index: int | None = None


@dataclass(slots=True)
class Answer:
    question_id: str
    gold: str


@dataclass(slots=True)
class Metadata:
    language: str
    total_tokens: int
    num_turns: int
    num_facts: int
    distractor_density: float
    difficulty: str
    target_tokens: int
    assistant_turns: int
    user_turns: int
    qa_style: str = "final_batch"


@dataclass(slots=True)
class Sample:
    id: str
    messages: list[Message]
    gold_facts: list[GoldFact]
    questions: list[Question]
    answers: list[Answer]
    metadata: Metadata

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Sample":
        return cls(
            id=raw["id"],
            messages=[Message(**item) for item in raw["messages"]],
            gold_facts=[GoldFact(**item) for item in raw["gold_facts"]],
            questions=[Question(**item) for item in raw["questions"]],
            answers=[Answer(**item) for item in raw["answers"]],
            metadata=Metadata(**raw["metadata"]),
        )


@dataclass(slots=True)
class QuestionScore:
    question_id: str
    prompt: str
    gold: str
    prediction: str
    normalized_gold: str
    normalized_prediction: str
    correct: bool
    answer_type: str


@dataclass(slots=True)
class ScoreResult:
    sample_id: str
    overall_score: float
    question_scores: list[QuestionScore]
    normalized_prediction: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "overall_score": self.overall_score,
            "question_scores": [asdict(item) for item in self.question_scores],
            "normalized_prediction": self.normalized_prediction,
            "errors": self.errors,
        }
