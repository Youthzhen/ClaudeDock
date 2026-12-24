"""Cheap deterministic token estimation used before real API usage arrives."""

from __future__ import annotations

import json
from typing import Any

from .models import Message, TextBlock, ToolResultBlock, ToolSpec, ToolUseBlock


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    other_chars = len(text) - ascii_chars
    # ~4 ASCII chars per token, ~1 token per CJK / non-ASCII character.
    return max(1, int(ascii_chars / 4 + other_chars))


def estimate_block_tokens(block: Any) -> int:
    if isinstance(block, TextBlock):
        return estimate_text_tokens(block.text)
    if isinstance(block, ToolUseBlock):
        payload = json.dumps(block.input, ensure_ascii=False)
        return 8 + estimate_text_tokens(block.name) + estimate_text_tokens(payload)
    if isinstance(block, ToolResultBlock):
        return 8 + estimate_text_tokens(block.content)
    return 0


def estimate_message_tokens(message: Message) -> int:
    return 4 + sum(estimate_block_tokens(b) for b in message.content)


def estimate_messages_tokens(messages: list[Message]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def estimate_tools_tokens(tools: list[ToolSpec]) -> int:
    if not tools:
        return 0
    payload = json.dumps([t.anthropic_schema() for t in tools], ensure_ascii=False)
    return estimate_text_tokens(payload)
