"""Rolling full-context API baseline.

This baseline simulates an online chat loop:
  1. Feed each benchmark user history turn to the model.
  2. Append the model's generated assistant reply to the conversation.
  3. Ask the final benchmark question turn and score the answer.

It is intentionally different from ``ulm_benchmark.cli evaluate-api``, which
sends the entire gold transcript once and only generates the final answer.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

from ulm_benchmark.harness import bucket_name, load_jsonl
from ulm_benchmark.runner import OpenAICompatibleConfig, OpenAICompatibleRunner
from ulm_benchmark.scoring import score_sample_response


HISTORY_SYSTEM_PROMPT = (
    "You are participating in a conversation. Reply briefly and naturally. "
    "Remember any stable personal details the user asks you to remember."
)

FINAL_DIRECTIVE = (
    "Return your answer as one line per question in the exact format "
    "`question_id: answer`. Do not add explanations or extra text."
)


class RollingRunner(OpenAICompatibleRunner):
    def run_messages(self, messages: list[dict[str, str]], *, max_tokens: int) -> str:
        original = self.config
        self.config = replace(original, max_output_tokens=max_tokens)
        try:
            response = self._post_json("/chat/completions", {
                "model": self.config.model,
                "messages": messages,
                "temperature": self.config.temperature,
                "stream": False,
                "max_tokens": max_tokens,
            })
            return self._extract_text(response)
        finally:
            self.config = original


def build_runner(args: argparse.Namespace) -> RollingRunner:
    os.environ.setdefault("ULM_API_KEY", "EMPTY")
    config = OpenAICompatibleConfig(
        base_url=args.base_url.rstrip("/"),
        api_key=os.environ.get("ULM_API_KEY", "EMPTY"),
        model=args.model,
        timeout_seconds=args.timeout_seconds,
        temperature=args.temperature,
        max_output_tokens=args.final_max_tokens,
    )
    return RollingRunner(config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rolling full-context API baseline")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="qwen2.5-7b-instruct")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--history-max-tokens", type=int, default=96)
    parser.add_argument("--final-max-tokens", type=int, default=2048)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()

    samples = load_jsonl(args.input)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    runner = build_runner(args)

    rows = []
    raw_responses = []
    per_bucket: dict[str, list[float]] = {}
    per_type: dict[str, list[bool]] = {}
    timings = []
    t_all = time.perf_counter()

    for sample_index, sample in enumerate(samples):
        user_turns = [message for message in sample.messages if message.role == "user"]
        history_turns = user_turns[:-1]
        final_turn = user_turns[-1]
        messages = [{"role": "system", "content": HISTORY_SYSTEM_PROMPT}]
        t_sample = time.perf_counter()

        for turn_index, turn in enumerate(history_turns, start=1):
            messages.append({"role": "user", "content": turn.content})
            reply = runner.run_messages(messages, max_tokens=args.history_max_tokens)
            messages.append({"role": "assistant", "content": reply})
            if args.progress_every and turn_index % args.progress_every == 0:
                elapsed = time.perf_counter() - t_sample
                print(
                    json.dumps({
                        "sample": sample.id,
                        "history_turns_done": turn_index,
                        "history_turns_total": len(history_turns),
                        "elapsed_seconds": round(elapsed, 3),
                    }),
                    flush=True,
                )

        messages.append({"role": "user", "content": f"{FINAL_DIRECTIVE}\n\n{final_turn.content}"})
        response = runner.run_messages(messages, max_tokens=args.final_max_tokens)
        score = score_sample_response(sample, response)
        sample_elapsed = time.perf_counter() - t_sample

        rows.append(score)
        raw_responses.append({"sample_id": sample.id, "response": response})
        bucket = bucket_name(sample.metadata.total_tokens)
        per_bucket.setdefault(bucket, []).append(score.overall_score)
        for question_score in score.question_scores:
            per_type.setdefault(question_score.answer_type, []).append(question_score.correct)
        timings.append({
            "sample_id": sample.id,
            "elapsed_seconds": sample_elapsed,
            "history_turns": len(history_turns),
            "api_calls": len(history_turns) + 1,
        })
        print(
            json.dumps({
                "sample": sample.id,
                "score": score.overall_score,
                "elapsed_seconds": round(sample_elapsed, 3),
                "api_calls": len(history_turns) + 1,
            }),
            flush=True,
        )

    payload = {
        "num_samples": len(rows),
        "average_score": sum(row.overall_score for row in rows) / len(rows) if rows else 0.0,
        "elapsed_seconds": time.perf_counter() - t_all,
        "per_bucket": {key: sum(values) / len(values) for key, values in sorted(per_bucket.items())},
        "per_question_type": {key: sum(values) / len(values) for key, values in sorted(per_type.items())},
        "timings": timings,
        "results": [row.to_dict() for row in rows],
        "raw_responses": raw_responses,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "num_samples": payload["num_samples"],
        "average_score": payload["average_score"],
        "elapsed_seconds": payload["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
