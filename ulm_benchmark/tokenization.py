"""Lightweight token estimation utilities."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    """Estimate token count with a cheap tokenizer-like heuristic."""
    if not text:
        return 0
    return len(TOKEN_RE.findall(text))


def estimate_message_tokens(role: str, content: str) -> int:
    return estimate_tokens(role) + estimate_tokens(content) + 2
