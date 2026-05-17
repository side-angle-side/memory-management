from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ulm_benchmark.generator import BenchmarkGenerator, GenerationConfig
from ulm_benchmark.harness import evaluate_dataset


class HarnessTests(unittest.TestCase):
    def test_evaluate_dataset_with_buckets(self) -> None:
        generator = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=9000,
                num_turns=28,
                num_facts=8,
                num_questions=5,
                seed=17,
            )
        )
        samples = generator.generate_dataset(2)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            generator.write_jsonl(samples, path)
            report = evaluate_dataset(path, "oracle")

        self.assertEqual(report["num_samples"], 2)
        self.assertEqual(report["average_score"], 1.0)
        self.assertTrue(report["per_bucket"])
        self.assertTrue(report["per_question_type"])
        self.assertEqual(len(report["results"]), 2)

    def test_evaluate_interleaved_dataset_reports_dimensions(self) -> None:
        generator = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=10000,
                num_turns=42,
                num_questions=5,
                seed=23,
                qa_style="interleaved_qa",
            )
        )
        samples = generator.generate_dataset(1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            generator.write_jsonl(samples, path)
            report = evaluate_dataset(path, "oracle")

        self.assertEqual(report["num_samples"], 1)
        self.assertEqual(report["average_score"], 1.0)
        self.assertEqual(set(report["per_dimension"]), {"D1", "D2", "D3", "D4", "D5"})


if __name__ == "__main__":
    unittest.main()
