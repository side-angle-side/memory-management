"""Remote model runners for OpenAI-compatible chat APIs."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .schema import Sample


@dataclass(slots=True)
class OpenAICompatibleConfig:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: int = 600
    temperature: float = 0.0
    max_output_tokens: int = 2048
    system_prompt: str = (
        "You are a careful assistant. Answer the user's final benchmark questions using only "
        "the conversation provided. Return one line per question in the format `question_id: answer`."
    )


class OpenAICompatibleRunner:
    def __init__(self, config: OpenAICompatibleConfig):
        self.config = config

    @classmethod
    def from_env(
        cls,
        *,
        default_base_url: str = "https://open.bigmodel.cn/api/paas/v4",
        default_model: str = "glm-4.7",
    ) -> "OpenAICompatibleRunner":
        load_dotenv()
        base_url = os.environ.get("ULM_API_BASE_URL", default_base_url).rstrip("/")
        api_key = os.environ["ULM_API_KEY"]
        model = os.environ.get("ULM_MODEL", default_model)
        timeout_seconds = int(os.environ.get("ULM_TIMEOUT_SECONDS", "600"))
        max_output_tokens = int(os.environ.get("ULM_MAX_OUTPUT_TOKENS", "2048"))
        temperature = float(os.environ.get("ULM_TEMPERATURE", "0"))
        return cls(
            OpenAICompatibleConfig(
                base_url=base_url,
                api_key=api_key,
                model=model,
                timeout_seconds=timeout_seconds,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        )

    def run_sample(self, sample: Sample) -> str:
        payload = {
            "model": self.config.model,
            "messages": self._build_messages(sample),
            "temperature": self.config.temperature,
            "stream": False,
            "max_tokens": self.config.max_output_tokens,
        }
        response = self._post_json("/chat/completions", payload)
        return self._extract_text(response)

    def _build_messages(self, sample: Sample) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.config.system_prompt}]
        for message in sample.messages[:-1]:
            messages.append({"role": message.role, "content": message.content})

        final_question = sample.messages[-1].content
        messages.append({"role": "user", "content": final_question})
        return messages

    def _post_json(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        request = urllib.request.Request(
            url=f"{self.config.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API request failed with status {exc.code}: {error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"API request failed: {exc}") from exc
        return json.loads(body)

    def _extract_text(self, response: dict[str, object]) -> str:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"Malformed API response: {response}")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "\n".join(part for part in parts if part)
        raise RuntimeError(f"Unsupported response content format: {content!r}")


def load_dotenv(path: str | None = None) -> None:
    dotenv_path = Path(path) if path else Path.cwd() / ".env"
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)
