"""Two-level context compression: microcompact old tool results, then rolling summary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from ..config import ContextConfig
from ..models import (
    Message,
    TextBlock,
    ToolResultBlock,
    Usage,
)
from ..tokens import estimate_message_tokens, estimate_messages_tokens, estimate_text_tokens
from ..trace import TraceRecorder

Summarizer = Callable[[list[Message], str | None], Awaitable[tuple[str, Usage]]]


@dataclass
class CompactionEvent:
    kind: str  # "microcompact" | "rolling_summary"
    before_tokens: int
    after_tokens: int
    replaced_count: int = 0
    saved_chars: int = 0
    summarized_messages: int = 0
    summary_chars: int = 0


def _render_transcript(messages: list[Message]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.role
        parts: list[str] = []
        for block in msg.content:
            if block.type == "text":
                if block.text.strip():
                    parts.append(block.text.strip())
            elif block.type == "tool_use":
                raw = str(block.input)
                if len(raw) > 300:
                    raw = raw[:300] + "..."
                parts.append(f"[tool_use {block.name} {raw}]")
            elif block.type == "tool_result":
                content = block.content.strip()
                if len(content) > 300:
                    content = content[:300] + "..."
                parts.append(f"[tool_result error={block.is_error} {content}]")
        if parts:
            lines.append(f"{role}: " + " ".join(parts))
    return "\n".join(lines)


class ExtractiveSummarizer:
    """Deterministic fallback summarizer (used offline and in tests)."""

    async def __call__(
        self, messages: list[Message], previous_summary: str | None
    ) -> tuple[str, Usage]:
        points: list[str] = []
        if previous_summary:
            points.append(f"(earlier summary) {previous_summary[:600]}")
        for msg in messages:
            text = msg.text().strip()
            if not text:
                for tu in msg.tool_uses():
                    text += f" [called {tu.name}]"
            if not text:
                continue
            text = " ".join(text.split())
            if len(text) > 140:
                text = text[:137] + "..."
            if msg.role == "user" and msg.has_tool_results():
                continue
            points.append(f"- {msg.role}: {text}")
        summary = "\n".join(points[:25])
        usage = Usage(
            input_tokens=estimate_messages_tokens(messages),
            output_tokens=estimate_text_tokens(summary),
        )
        return summary, usage


class LLMSummarizer:
    """Uses the agent's LLM provider to produce a compact rolling summary."""

    SYSTEM_PROMPT = (
        "You compress conversation history for a coding agent. Produce a concise, factual "
        "running summary. Preserve user requirements, decisions, file paths, commands, open "
        "tasks and unresolved errors. Do not invent details."
    )

    def __init__(self, provider: Any):
        self.provider = provider

    async def __call__(
        self, messages: list[Message], previous_summary: str | None
    ) -> tuple[str, Usage]:
        from ..llm.base import collect_text

        transcript = _render_transcript(messages)
        if len(transcript) > 24_000:
            transcript = transcript[:12_000] + "\n...\n" + transcript[-11_500:]
        parts = []
        if previous_summary:
            parts.append(f"Previous summary:\n{previous_summary}\n")
        parts.append(f"Conversation to summarize:\n{transcript}")
        parts.append("Return an updated summary (<= 600 Chinese characters or 400 English words).")
        text, usage = await collect_text(
            self.provider,
            system=self.SYSTEM_PROMPT,
            messages=[Message.user("\n".join(parts))],
        )
        if not text:
            text, fallback_usage = await ExtractiveSummarizer()(messages, previous_summary)
            usage = usage + fallback_usage
        return text.strip(), usage


class ContextManager:
    """Maintains the working message list for one agent session."""

    def __init__(
        self,
        config: ContextConfig | None = None,
        *,
        summarizer: Summarizer | None = None,
        trace: TraceRecorder | None = None,
        agent_id: str = "main",
        enable_microcompact: bool = True,
        enable_rolling_summary: bool = True,
    ):
        self.config = config or ContextConfig()
        self.summarizer: Summarizer = summarizer or ExtractiveSummarizer()
        self.trace = trace
        self.agent_id = agent_id
        self.enable_microcompact = enable_microcompact
        self.enable_rolling_summary = enable_rolling_summary
        self.messages: list[Message] = []
        self.summary: str | None = None
        self.microcompact_count = 0
        self.rolling_summary_count = 0
        self.last_prompt_tokens: int = 0

    # -- history -----------------------------------------------------------
    def append(self, message: Message) -> None:
        self.messages.append(message)

    def estimate_tokens(self, extra_tokens: int = 0) -> int:
        total = estimate_messages_tokens(self.messages) + extra_tokens
        if self.summary:
            total += estimate_text_tokens(self.summary) + 8
        return total

    def ratio(self, extra_tokens: int = 0) -> float:
        return self.estimate_tokens(extra_tokens) / self.config.budget

    # -- compaction --------------------------------------------------------
    async def maybe_compact(self, extra_tokens: int = 0) -> list[CompactionEvent]:
        events: list[CompactionEvent] = []
        total = self.estimate_tokens(extra_tokens)
        if total < self.config.high_tokens:
            return events

        if self.enable_microcompact:
            ev = self._microcompact(extra_tokens)
            if ev is not None:
                events.append(ev)
                total = self.estimate_tokens(extra_tokens)

        # High/low hysteresis: only pay for a summary call if microcompact
        # did not bring us back under the low watermark.
        if self.enable_rolling_summary and total > self.config.low_tokens:
            ev = await self._rolling_summary(extra_tokens)
            if ev is not None:
                events.append(ev)
        return events

    def _microcompact(self, extra_tokens: int) -> CompactionEvent | None:
        before = self.estimate_tokens(extra_tokens)
        refs: list[tuple[int, int, ToolResultBlock]] = []
        for mi, msg in enumerate(self.messages):
            for bi, block in enumerate(msg.content):
                if isinstance(block, ToolResultBlock):
                    refs.append((mi, bi, block))
        if len(refs) <= self.config.keep_recent_tool_results:
            return None
        old_refs = refs[: -self.config.keep_recent_tool_results]
        saved_chars = 0
        replaced = 0
        for mi, bi, block in old_refs:
            if block.content.startswith("[microcompacted tool result"):
                continue
            original_len = len(block.content)
            placeholder = (
                f"[microcompacted tool result: {original_len} chars omitted; "
                f"is_error={block.is_error}]"
            )
            if original_len <= len(placeholder):
                continue
            block.content = placeholder
            saved_chars += original_len - len(placeholder)
            replaced += 1
        if replaced == 0:
            return None
        after = self.estimate_tokens(extra_tokens)
        self.microcompact_count += 1
        ev = CompactionEvent(
            kind="microcompact",
            before_tokens=before,
            after_tokens=after,
            replaced_count=replaced,
            saved_chars=saved_chars,
        )
        self._record_event(ev)
        return ev

    def _split_for_summary(self) -> int | None:
        n = len(self.messages)
        if n <= 2:
            return None
        keep = max(1, self.config.keep_recent_messages)
        target = max(1, n - keep)

        # Prefer starting the kept tail at a plain user message (a turn boundary).
        cut: int | None = None
        for i in range(target, 0, -1):
            m = self.messages[i]
            if m.role == "user" and not m.has_tool_results():
                cut = i
                break
        if cut is None:
            for i in range(target + 1, n):
                m = self.messages[i]
                if m.role == "user" and not m.has_tool_results():
                    cut = i
                    break
        if cut is None:
            # Single long turn: cut before an assistant message so tool_use /
            # tool_result pairs stay together; a synthetic user turn is prepended.
            for i in range(target, 0, -1):
                if self.messages[i].role == "assistant":
                    cut = i
                    break
        if cut is None or cut <= 0 or cut >= n:
            return None
        return cut

    async def _rolling_summary(self, extra_tokens: int) -> CompactionEvent | None:
        cut = self._split_for_summary()
        if cut is None:
            return None
        before = self.estimate_tokens(extra_tokens)
        older = self.messages[:cut]
        recent = self.messages[cut:]
        try:
            summary_text, usage = await self.summarizer(older, self.summary)
        except Exception:
            summary_text, usage = await ExtractiveSummarizer()(older, self.summary)
        summary_text = (summary_text or "").strip()
        if not summary_text:
            summary_text, usage = await ExtractiveSummarizer()(older, self.summary)
        if len(summary_text) > 4_000:
            summary_text = summary_text[:4_000]
        self.summary = summary_text
        if recent and recent[0].role != "user":
            from ..models import Message as _M

            recent = [_M.user("[Conversation compacted; continue the task.]"), *recent]
        # If recent starts with tool_result-only user message we would have cut differently,
        # so this is safe. Keep messages list free of dangling tool results.
        self.messages = recent
        after = self.estimate_tokens(extra_tokens)
        self.rolling_summary_count += 1
        if self.trace is not None:
            self.trace.usage(usage, call_kind="summary", agent_id=self.agent_id)
        ev = CompactionEvent(
            kind="rolling_summary",
            before_tokens=before,
            after_tokens=after,
            summarized_messages=len(older),
            summary_chars=len(summary_text),
        )
        self._record_event(ev)
        return ev

    def _record_event(self, ev: CompactionEvent) -> None:
        if self.trace is not None:
            self.trace.record(
                "compaction",
                agent_id=self.agent_id,
                kind=ev.kind,
                before_tokens=ev.before_tokens,
                after_tokens=ev.after_tokens,
                replaced_count=ev.replaced_count,
                saved_chars=ev.saved_chars,
                summarized_messages=ev.summarized_messages,
                summary_chars=ev.summary_chars,
            )

    def summary_prompt(self) -> str:
        if not self.summary:
            return ""
        return (
            "<conversation_summary>\n"
            "The earlier conversation was compacted. Use this summary as context:\n"
            f"{self.summary}\n</conversation_summary>"
        )
