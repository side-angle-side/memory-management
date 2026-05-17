"""Command-line entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import BenchmarkGenerator, GenerationConfig
from .harness import evaluate_dataset, evaluate_dataset_with_runner
from .runner import OpenAICompatibleRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ultra-long memory benchmark toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate benchmark samples")
    generate.add_argument("--output", required=True)
    generate.add_argument("--num-samples", type=int, default=3)
    generate.add_argument("--target-tokens", type=int, default=1_000_000)
    generate.add_argument("--num-turns", type=int, default=2400)
    generate.add_argument("--num-facts", type=int, default=24)
    generate.add_argument("--num-questions", type=int, default=18)
    generate.add_argument("--distractor-density", type=float, default=0.88)
    generate.add_argument("--difficulty", default="ultra")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--qa-style", choices=["final_batch", "interleaved_qa"], default="final_batch")
    generate.add_argument("--dimensions", default="D1,D2,D3,D4,D5")

    evaluate = subparsers.add_parser("evaluate", help="Run a built-in baseline")
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--baseline", default="oracle", choices=["oracle", "tail"])
    evaluate.add_argument("--output")

    evaluate_api = subparsers.add_parser("evaluate-api", help="Run evaluation via an OpenAI-compatible API")
    evaluate_api.add_argument("--input", required=True)
    evaluate_api.add_argument("--output")
    evaluate_api.add_argument("--base-url", default=None)
    evaluate_api.add_argument("--model", default=None)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "generate":
        config = GenerationConfig(
            target_tokens=args.target_tokens,
            num_turns=args.num_turns,
            num_facts=args.num_facts,
            num_questions=args.num_questions,
            distractor_density=args.distractor_density,
            difficulty=args.difficulty,
            seed=args.seed,
            qa_style=args.qa_style,
            dimensions=tuple(item.strip() for item in args.dimensions.split(",") if item.strip()),
        )
        generator = BenchmarkGenerator(config)
        samples = generator.generate_dataset(args.num_samples)
        generator.write_jsonl(samples, args.output)
        print(json.dumps({"output": args.output, "num_samples": len(samples)}, indent=2))
        return

    if args.command == "evaluate":
        results = evaluate_dataset(args.input, args.baseline)
        print(json.dumps(results, indent=2))
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    if args.command == "evaluate-api":
        if args.base_url is not None:
            import os
            os.environ["ULM_API_BASE_URL"] = args.base_url
        if args.model is not None:
            import os
            os.environ["ULM_MODEL"] = args.model
        runner = OpenAICompatibleRunner.from_env()
        results = evaluate_dataset_with_runner(args.input, runner)
        print(json.dumps(results, indent=2))
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    raise RuntimeError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
