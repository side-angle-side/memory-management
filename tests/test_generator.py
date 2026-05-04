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


if __name__ == "__main__":
    unittest.main()
