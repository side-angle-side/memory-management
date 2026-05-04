from __future__ import annotations

import unittest

from ulm_benchmark.generator import BenchmarkGenerator, GenerationConfig
from ulm_benchmark.scoring import normalize_answer, score_sample_response


class ScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=6000,
                num_turns=20,
                num_facts=6,
                num_questions=4,
                seed=5,
            )
        ).generate_sample("sample-score")

    def test_normalize_answer_strips_case_and_punctuation(self) -> None:
        self.assertEqual(normalize_answer("  Hello, WORLD! "), "hello world")

    def test_perfect_response_scores_one(self) -> None:
        lines = [f"{answer.question_id}: {answer.gold}" for answer in self.sample.answers]
        result = score_sample_response(self.sample, "\n".join(lines))
        self.assertEqual(result.overall_score, 1.0)
        self.assertEqual(result.errors, [])

    def test_missing_answers_are_reported(self) -> None:
        result = score_sample_response(self.sample, "q-000: wrong")
        self.assertLess(result.overall_score, 1.0)
        self.assertTrue(result.errors)


if __name__ == "__main__":
    unittest.main()
