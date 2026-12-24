"""Scripted offline provider used by unit tests, the CLI demo and eval dry-runs."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from ..models import (
    LLMEvent,
    Message,
    StreamDone,
    TextBlock,
    TextDelta,
    ToolCallArgsDelta,
    ToolCallReady,
    ToolCallStarted,
    ToolSpec,
    ToolUseBlock,
    Usage,
)
from ..tokens import (
    estimate_block_tokens,
    estimate_messages_tokens,
    estimate_text_tokens,
    estimate_tools_tokens,
)
from .base import BaseLLMProvider


@dataclass
class ScriptedToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    args_deltas: int = 3

    @classmethod
    def from_any(cls, raw: Any) -> "ScriptedToolCall":
        if isinstance(raw, ScriptedToolCall):
            return raw
        if isinstance(raw, dict):
            return cls(
                name=raw["name"],
                arguments=dict(raw.get("arguments", raw.get("args", {}))),
                args_deltas=int(raw.get("args_deltas", 3)),
            )
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            return cls(name=raw[0], arguments=dict(raw[1]))
        raise ValueError(f"unsupported scripted tool call: {raw!r}")


@dataclass
class ScriptedTurn:
    text: str = ""
    tool_calls: list[ScriptedToolCall] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ScriptedTurn":
        calls = raw.get("tool_calls", raw.get("tools", []))
        return cls(
            text=raw.get("text", ""),
            tool_calls=[ScriptedToolCall.from_any(c) for c in calls],
        )


def turns_from_script(script: list[Any]) -> list[ScriptedTurn]:
    return [ScriptedTurn.from_dict(s) if isinstance(s, dict) else s for s in script]


class ScriptedLLM(BaseLLMProvider):
    """Plays back a fixed list of assistant turns.

    The provider still streams argument deltas one tool call at a time so the
    scheduler's early-execution and conflict-avoidance paths are exercised.
    """

    name = "fake"

    def __init__(
        self,
        turns: list[ScriptedTurn | dict[str, Any]],
        *,
        chunk_delay: float = 0.0,
        tool_gap_delay: float = 0.0,
        final_reply: str = "任务已完成。",
        subagent_reply: str = "子任务已完成。",
        subagent_turns: list[ScriptedTurn | dict[str, Any]] | None = None,
        model: str = "fake-scripted",
    ):
        self.turns: list[ScriptedTurn] = [
            t if isinstance(t, ScriptedTurn) else ScriptedTurn.from_dict(t) for t in turns
        ]
        self.chunk_delay = chunk_delay
        self.tool_gap_delay = tool_gap_delay
        self.final_reply = final_reply
        self.subagent_reply = subagent_reply
        self.subagent_turns = (
            [
                t if isinstance(t, ScriptedTurn) else ScriptedTurn.from_dict(t)
                for t in subagent_turns
            ]
            if subagent_turns is not None
            else None
        )
        self.model = model
        self.requests: list[dict[str, Any]] = []
        self._turn_index = 0
        self._call_id = 0

    async def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> AsyncIterator[LLMEvent]:
        self.requests.append(
            {
                "system": system,
                "messages": copy.deepcopy(messages),
                "tools": [t.name for t in tools],
            }
        )

        if self._turn_index < len(self.turns):
            turn = self.turns[self._turn_index]
            self._turn_index += 1
        else:
            turn = ScriptedTurn(text=self.final_reply)

        blocks: list[Any] = []
        if turn.text:
            blocks.append(TextBlock(type="text", text=turn.text))
            yield TextDelta(text=turn.text)

        for i, call in enumerate(turn.tool_calls):
            self._call_id += 1
            call_id = f"toolu_fake_{self._call_id:04d}"
            blocks.append(
                ToolUseBlock(type="tool_use", id=call_id, name=call.name, input=call.arguments)
            )
            yield ToolCallStarted(index=i, id=call_id, name=call.name)
            payload = json.dumps(call.arguments, ensure_ascii=False)
            chunks = max(1, min(call.args_deltas, len(payload)))
            step = max(1, (len(payload) + chunks - 1) // chunks)
            for start in range(0, len(payload), step):
                yield ToolCallArgsDelta(index=i, partial_json=payload[start : start + step])
                if self.chunk_delay:
                    await asyncio.sleep(self.chunk_delay)
            yield ToolCallReady(index=i, id=call_id, name=call.name, arguments=call.arguments)
            if self.tool_gap_delay:
                await asyncio.sleep(self.tool_gap_delay)

        message = Message(role="assistant", content=blocks)

        prompt_tokens = (
            estimate_text_tokens(system)
            + estimate_messages_tokens(messages)
            + estimate_tools_tokens(tools)
        )
        completion_tokens = sum(estimate_block_tokens(b) for b in blocks) + 4
        usage = Usage(input_tokens=prompt_tokens, output_tokens=completion_tokens)
        yield StreamDone(
            message=message,
            usage=usage,
            stop_reason="tool_use" if turn.tool_calls else "end_turn",
        )

    def fork(self) -> "ScriptedLLM":
        turns = self.subagent_turns
        if turns is None:
            turns = [ScriptedTurn(text=self.subagent_reply)]
        return ScriptedLLM(
            turns=turns,
            chunk_delay=self.chunk_delay,
            tool_gap_delay=self.tool_gap_delay,
            final_reply=self.final_reply,
            subagent_reply=self.subagent_reply,
        )
