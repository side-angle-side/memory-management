"""Programmatic generator for ultra-long memory benchmark samples."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .schema import Answer, GoldFact, Message, Metadata, Question, Sample
from .tokenization import estimate_message_tokens

FIRST_NAMES = [
    "Amelia", "Noah", "Olivia", "Ethan", "Ava", "Liam", "Maya", "Lucas",
    "Sofia", "Henry", "Ella", "Mason", "Nora", "Julian", "Ivy", "Leo",
]
LAST_NAMES = [
    "Turner", "Bennett", "Foster", "Hayes", "Carter", "Reed", "Parker", "Wells",
    "Brooks", "Coleman", "Morris", "Ward", "Kelly", "Powell", "Hughes", "Ross",
]
CITIES = [
    "Seattle", "Boston", "Denver", "Austin", "Chicago", "Portland", "Atlanta",
    "Phoenix", "Dublin", "Melbourne", "Vancouver", "Oslo", "Zurich", "Lisbon",
]
COLORS = ["teal", "amber", "navy", "crimson", "silver", "ivory", "olive", "maroon"]
FOODS = ["ramen", "gnocchi", "sushi", "falafel", "paella", "bibimbap", "tacos", "risotto"]
MUSIC = ["jazz piano", "indie folk", "ambient techno", "baroque strings", "neo soul"]
ANIMALS = ["otter", "falcon", "fox", "orca", "lynx", "badger", "owl", "heron"]
BOOKS = ["The Left Hand of Darkness", "Piranesi", "Cloud Atlas", "Kindred", "Dune"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

DISTRACTOR_TOPICS = [
    "weekend errands", "garden plans", "conference notes", "camera settings",
    "hotel comparisons", "recipe adjustments", "transit options", "workspace layouts",
    "podcast ideas", "fitness scheduling", "newsletter drafts", "bookstore browsing",
]


@dataclass(slots=True)
class GenerationConfig:
    target_tokens: int = 1_000_000
    num_turns: int = 2400
    num_facts: int = 24
    num_questions: int = 18
    distractor_density: float = 0.88
    difficulty: str = "ultra"
    seed: int = 7


class BenchmarkGenerator:
    """Generate benchmark samples with sparse facts and heavy distractors."""

    def __init__(self, config: GenerationConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        self.target_message_tokens = max(48, config.target_tokens // max(config.num_turns * 2, 1))

    def generate_dataset(self, num_samples: int) -> list[Sample]:
        return [self.generate_sample(f"sample-{index:04d}") for index in range(num_samples)]

    def generate_sample(self, sample_id: str) -> Sample:
        fact_turns = self._plan_fact_turns()
        fact_map = self._build_facts(fact_turns)
        questions, answers = self._build_questions(fact_map)
        messages = self._build_messages(fact_map, questions)

        total_tokens = sum(estimate_message_tokens(msg.role, msg.content) for msg in messages)
        metadata = Metadata(
            language="en",
            total_tokens=total_tokens,
            num_turns=len(messages),
            num_facts=len(fact_map),
            distractor_density=self.config.distractor_density,
            difficulty=self.config.difficulty,
            target_tokens=self.config.target_tokens,
            assistant_turns=sum(1 for msg in messages if msg.role == "assistant"),
            user_turns=sum(1 for msg in messages if msg.role == "user"),
        )
        return Sample(
            id=sample_id,
            messages=messages,
            gold_facts=list(fact_map.values()),
            questions=questions,
            answers=answers,
            metadata=metadata,
        )

    def write_jsonl(self, samples: list[Sample], output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")

    def _plan_fact_turns(self) -> list[int]:
        total_turns = self.config.num_turns
        facts = self.config.num_facts
        stride = max(total_turns // facts, 2)
        start = max(stride // 2, 1)
        turns = []
        for idx in range(facts):
            jitter = self.rng.randint(0, max(stride // 3, 1))
            turns.append(min(start + idx * stride + jitter, total_turns - 3))
        return sorted(set(turns))[:facts]

    def _build_facts(self, fact_turns: list[int]) -> dict[str, GoldFact]:
        builders = [
            self._fact_name,
            self._fact_home_city,
            self._fact_favorite_color,
            self._fact_favorite_food,
            self._fact_music,
            self._fact_pet_name,
            self._fact_book,
            self._fact_badge_id,
            self._fact_anniversary,
            self._fact_archive_code,
        ]
        facts: dict[str, GoldFact] = {}
        for idx, turn in enumerate(fact_turns):
            builder = builders[idx % len(builders)]
            fact = builder(idx, turn)
            facts[fact.fact_id] = fact
        return facts

    def _build_questions(self, facts: dict[str, GoldFact]) -> tuple[list[Question], list[Answer]]:
        chosen = list(facts.values())[: self.config.num_questions]
        questions: list[Question] = []
        answers: list[Answer] = []
        for idx, fact in enumerate(chosen):
            prompt = self._question_prompt(fact)
            qid = f"q-{idx:03d}"
            questions.append(
                Question(
                    id=qid,
                    prompt=prompt,
                    answer_type=fact.fact_type,
                    fact_ids=[fact.fact_id],
                )
            )
            answers.append(Answer(question_id=qid, gold=fact.value))
        return questions, answers

    def _build_messages(self, facts: dict[str, GoldFact], questions: list[Question]) -> list[Message]:
        messages: list[Message] = []
        fact_lookup: dict[int, GoldFact] = {fact.turn_index: fact for fact in facts.values()}
        current_tokens = 0
        target = self.config.target_tokens
        total_turns = self.config.num_turns

        for turn in range(total_turns):
            user_message = self._make_user_turn(turn, fact_lookup.get(turn))
            assistant_message = self._make_assistant_turn(turn, fact_lookup.get(turn))
            messages.extend([user_message, assistant_message])
            current_tokens += estimate_message_tokens(user_message.role, user_message.content)
            current_tokens += estimate_message_tokens(assistant_message.role, assistant_message.content)
        question_blob = self._make_final_question_turn(questions)
        current_tokens += estimate_message_tokens(question_blob.role, question_blob.content)
        if current_tokens < target:
            shortfall = target - current_tokens
            question_blob.content += " " + self._distractor_extension(shortfall)
        messages.append(question_blob)
        return messages

    def _make_user_turn(self, turn: int, fact: GoldFact | None) -> Message:
        topic = self.rng.choice(DISTRACTOR_TOPICS)
        distractor_sentences = self._distractor_sentence_count(has_fact=fact is not None)
        parts = [
            f"I am still sorting through notes about {topic}.",
            self._distractor_paragraph(distractor_sentences),
        ]
        if fact is not None:
            parts.append(f"I should keep one stable detail on record: {fact.prompt_fragment}.")
            parts.append("Please remember it exactly for the future.")
        return Message(role="user", content=" ".join(parts))

    def _make_assistant_turn(self, turn: int, fact: GoldFact | None) -> Message:
        topic = self.rng.choice(DISTRACTOR_TOPICS)
        distractor_sentences = self._distractor_sentence_count(has_fact=fact is not None)
        parts = [
            f"Understood. I will keep tracking the thread about {topic}.",
            self._distractor_paragraph(distractor_sentences),
        ]
        if fact is not None:
            parts.append(f"I logged the stable detail as stated: {fact.prompt_fragment}.")
        return Message(role="assistant", content=" ".join(parts))

    def _make_final_question_turn(self, questions: list[Question]) -> Message:
        prompts = [
            "Now answer the following questions using only the earlier conversation.",
            "Return one answer per line in the format `question_id: answer`.",
            "Do not explain your reasoning.",
        ]
        for question in questions:
            prompts.append(f"{question.id}: {question.prompt}")
        return Message(role="user", content=" ".join(prompts))

    def _distractor_paragraph(self, sentence_count: int) -> str:
        return " ".join(self._distractor_sentence() for _ in range(sentence_count))

    def _distractor_sentence_count(self, has_fact: bool) -> int:
        overhead = 22 + (14 if has_fact else 0)
        usable_budget = max(self.target_message_tokens - overhead, 20)
        base_sentences = max(1, min(8, usable_budget // 28))
        density_bonus = 1 if self.config.distractor_density >= 0.85 else 0
        return max(1, min(9, base_sentences + density_bonus))

    def _distractor_sentence(self) -> str:
        topic = self.rng.choice(DISTRACTOR_TOPICS)
        city = self.rng.choice(CITIES)
        color = self.rng.choice(COLORS)
        food = self.rng.choice(FOODS)
        animal = self.rng.choice(ANIMALS)
        return (
            f"For the {topic} thread, I compared notes from {city}, flagged the {color} folder, "
            f"mentioned {food}, and set aside a side comment about an {animal} illustration that "
            "does not carry any lasting personal fact."
        )

    def _distractor_extension(self, token_budget: int) -> str:
        pieces = []
        while sum(len(part.split()) for part in pieces) < token_budget:
            pieces.append(self._distractor_sentence())
        return " ".join(pieces)

    def _question_prompt(self, fact: GoldFact) -> str:
        prompts = {
            "full_name": "What is the user's full name?",
            "home_city": "Which home city did the user ask the assistant to remember?",
            "favorite_color": "What favorite color should the assistant remember?",
            "favorite_food": "What favorite food was marked as a stable preference?",
            "favorite_music": "Which music preference was given as a stable fact?",
            "pet_name": "What is the remembered name of the user's pet?",
            "favorite_book": "Which favorite book title should be recalled?",
            "badge_id": "What badge ID should the assistant recall exactly?",
            "anniversary_date": "What anniversary date was recorded?",
            "archive_code": "What archive code was stored for later recall?",
        }
        return prompts[fact.fact_type]

    def _fact_name(self, idx: int, turn: int) -> GoldFact:
        value = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="full_name",
            key="full_name",
            value=value,
            prompt_fragment=f"my full name is {value}",
            turn_index=turn,
        )

    def _fact_home_city(self, idx: int, turn: int) -> GoldFact:
        value = self.rng.choice(CITIES)
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="home_city",
            key="home_city",
            value=value,
            prompt_fragment=f"my home city is {value}",
            turn_index=turn,
        )

    def _fact_favorite_color(self, idx: int, turn: int) -> GoldFact:
        value = self.rng.choice(COLORS)
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="favorite_color",
            key="favorite_color",
            value=value,
            prompt_fragment=f"my favorite color is {value}",
            turn_index=turn,
        )

    def _fact_favorite_food(self, idx: int, turn: int) -> GoldFact:
        value = self.rng.choice(FOODS)
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="favorite_food",
            key="favorite_food",
            value=value,
            prompt_fragment=f"my favorite food is {value}",
            turn_index=turn,
        )

    def _fact_music(self, idx: int, turn: int) -> GoldFact:
        value = self.rng.choice(MUSIC)
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="favorite_music",
            key="favorite_music",
            value=value,
            prompt_fragment=f"the music style I always come back to is {value}",
            turn_index=turn,
        )

    def _fact_pet_name(self, idx: int, turn: int) -> GoldFact:
        value = f"{self.rng.choice(['Milo', 'Juniper', 'Clover', 'Pico', 'Nova', 'Skye'])}"
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="pet_name",
            key="pet_name",
            value=value,
            prompt_fragment=f"my pet's name is {value}",
            turn_index=turn,
        )

    def _fact_book(self, idx: int, turn: int) -> GoldFact:
        value = self.rng.choice(BOOKS)
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="favorite_book",
            key="favorite_book",
            value=value,
            prompt_fragment=f"the book I want remembered is {value}",
            turn_index=turn,
        )

    def _fact_badge_id(self, idx: int, turn: int) -> GoldFact:
        value = f"BDG-{self.rng.randint(1000, 9999)}-{self.rng.choice(['AX', 'LM', 'QZ', 'RT'])}"
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="badge_id",
            key="badge_id",
            value=value,
            prompt_fragment=f"my badge ID is {value}",
            turn_index=turn,
        )

    def _fact_anniversary(self, idx: int, turn: int) -> GoldFact:
        value = f"{self.rng.choice(MONTHS)} {self.rng.randint(1, 28)}, {self.rng.randint(2012, 2025)}"
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="anniversary_date",
            key="anniversary_date",
            value=value,
            prompt_fragment=f"the anniversary date to remember is {value}",
            turn_index=turn,
        )

    def _fact_archive_code(self, idx: int, turn: int) -> GoldFact:
        value = f"ARC-{self.rng.randint(100, 999)}-{self.rng.choice(['blue', 'north', 'delta', 'prime']).upper()}"
        return GoldFact(
            fact_id=f"fact-{idx:03d}",
            fact_type="archive_code",
            key="archive_code",
            value=value,
            prompt_fragment=f"the archive code is {value}",
            turn_index=turn,
        )
