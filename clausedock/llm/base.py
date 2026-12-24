"""LLM provider interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from ..models import LLMEvent, Message, TextDelta, ToolSpec, Usage


class LLMError(RuntimeError):
    """Raised when an LLM provider fails after retries."""


class BaseLLMProvider(ABC):
    name: str = "base"
    model: str = ""

    @abstractmethod
    async def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> AsyncIterator[LLMEvent]:
        raise NotImplementedError

    def fork(self) -> "BaseLLMProvider":
        """Return a provider for a subagent. Stateless providers return self."""
        return self


async def collect_text(
    provider: BaseLLMProvider,
    *,
    system: str,
    messages: list[Message],
) -> tuple[str, Usage]:
    """Run a non-tool completion (used for rolling summaries)."""
    parts: list[str] = []
    usage = Usage()
    async for ev in provider.stream(system=system, messages=messages, tools=[]):
        if isinstance(ev, TextDelta):
            parts.append(ev.text)
        elif ev.type == "stream_done":
            usage = ev.usage  # type: ignore[union-attr]
    return "".join(parts).strip(), usage
