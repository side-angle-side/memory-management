from __future__ import annotations

import unittest

from ulm_benchmark.generator import BenchmarkGenerator, GenerationConfig


class GeneratorTests(unittest.TestCase):
    def test_sample_has_expected_shape(self) -> None:
        generator = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=12000,
                num_turns=32,
                num_facts=8,
                num_questions=6,
                seed=11,
            )
        )
        sample = generator.generate_sample("sample-test")

        self.assertEqual(sample.id, "sample-test")
        self.assertEqual(sample.metadata.language, "en")
        self.assertEqual(len(sample.gold_facts), 8)
        self.assertEqual(len(sample.questions), 6)
        self.assertEqual(len(sample.answers), 6)
        self.assertGreaterEqual(sample.metadata.total_tokens, 10000)
        self.assertGreaterEqual(sample.metadata.num_turns, 65)

    def test_questions_reference_existing_facts(self) -> None:
        generator = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=8000,
                num_turns=24,
                num_facts=7,
                num_questions=5,
                seed=13,
            )
        )
        sample = generator.generate_sample("sample-facts")
        fact_ids = {fact.fact_id for fact in sample.gold_facts}
        for question in sample.questions:
            self.assertTrue(set(question.fact_ids).issubset(fact_ids))

    def test_interleaved_sample_marks_question_turns_and_dimensions(self) -> None:
        generator = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=10000,
                num_turns=40,
                num_facts=8,
                num_questions=5,
                seed=19,
                qa_style="interleaved_qa",
            )
        )
        sample = generator.generate_sample("sample-interleaved")

        self.assertEqual(sample.metadata.qa_style, "interleaved_qa")
        self.assertEqual([question.dimension for question in sample.questions], ["D1", "D2", "D3", "D4", "D5"])
        self.assertEqual({answer.gold for answer in sample.answers if answer.question_id in {"q-003", "q-004"}}, {"unknown"})
        for question in sample.questions:
            self.assertIsNotNone(question.message_index)
            message = sample.messages[question.message_index]
            self.assertEqual(message.role, "user")
            self.assertIn(question.id, message.content)
            self.assertIn("Return exactly one line", message.content)


if __name__ == "__main__":
    unittest.main()
