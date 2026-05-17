from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from ulm_benchmark.generator import BenchmarkGenerator, GenerationConfig
from ulm_benchmark.runner import OpenAICompatibleRunner


class FakeResponse:
    def __init__(self, payload: dict[str, object]):
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=5000,
                num_turns=12,
                num_facts=4,
                num_questions=3,
                seed=3,
            )
        ).generate_sample("sample-runner")

    def test_runner_extracts_text(self) -> None:
        with patch.dict(os.environ, {"ULM_API_KEY": "test-key"}, clear=False):
            with patch("urllib.request.urlopen", return_value=FakeResponse({
                "choices": [{"message": {"content": "q-000: Alice"}}]
            })):
                runner = OpenAICompatibleRunner.from_env(default_base_url="https://example.com", default_model="demo-model")
                text = runner.run_sample(self.sample)
        self.assertEqual(text, "q-000: Alice")

    def test_from_env_reads_configuration(self) -> None:
        env = {
            "ULM_API_BASE_URL": "https://example.com/v1",
            "ULM_API_KEY": "secret",
            "ULM_MODEL": "glm-demo",
            "ULM_TIMEOUT_SECONDS": "12",
            "ULM_MAX_OUTPUT_TOKENS": "321",
            "ULM_TEMPERATURE": "0.2",
        }
        with patch.dict(os.environ, env, clear=False):
            runner = OpenAICompatibleRunner.from_env()
        self.assertEqual(runner.config.base_url, "https://example.com/v1")
        self.assertEqual(runner.config.model, "glm-demo")
        self.assertEqual(runner.config.timeout_seconds, 12)
        self.assertEqual(runner.config.max_output_tokens, 321)

    def test_runner_collects_interleaved_predictions(self) -> None:
        sample = BenchmarkGenerator(
            GenerationConfig(
                target_tokens=7000,
                num_turns=24,
                num_questions=2,
                seed=29,
                qa_style="interleaved_qa",
                dimensions=("D1", "D5"),
            )
        ).generate_sample("sample-interleaved-runner")
        fake_responses = [
            FakeResponse({"choices": [{"message": {"content": f"{sample.questions[0].id}: teal"}}]}),
            FakeResponse({"choices": [{"message": {"content": f"{sample.questions[1].id}: unknown"}}]}),
        ]
        with patch.dict(os.environ, {"ULM_API_KEY": "test-key"}, clear=False):
            with patch("urllib.request.urlopen", side_effect=fake_responses) as urlopen:
                runner = OpenAICompatibleRunner.from_env(default_base_url="https://example.com", default_model="demo-model")
                predictions = runner.run_sample_predictions(sample)

        self.assertEqual(predictions[sample.questions[0].id], "teal")
        self.assertEqual(predictions[sample.questions[1].id], "unknown")
        self.assertEqual(urlopen.call_count, 2)


if __name__ == "__main__":
    unittest.main()
