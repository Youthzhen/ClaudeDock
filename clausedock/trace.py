"""Unified trace recorder shared by agent runs, subagents and the evaluator."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .models import Usage


class TraceRecorder:
    """Collects structured events for one top-level run.

    Events are numbered monotonically and can be flushed as JSONL so that the
    benchmark harness (or a human) can inspect exactly what happened.
    """

    def __init__(self, trace_id: str | None = None, output_path: str | Path | None = None):
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.output_path = Path(output_path) if output_path else None
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._file = None
        if self.output_path:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.output_path.open("a", encoding="utf-8")

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None

    def record(self, type: str, *, agent_id: str = "main", **data: Any) -> dict[str, Any]:
        with self._lock:
            event = {
                "seq": len(self.events) + 1,
                "ts": round(time.time(), 6),
                "trace_id": self.trace_id,
                "agent_id": agent_id,
                "type": type,
                **data,
            }
            self.events.append(event)
            if self._file:
                self._file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                self._file.flush()
            return event

    def usage(
        self,
        usage: Usage,
        *,
        call_kind: str = "agent",
        agent_id: str = "main",
        model: str | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        return self.record(
            "llm_usage",
            agent_id=agent_id,
            call_kind=call_kind,
            model=model,
            turn=turn,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            cache_creation_input_tokens=usage.cache_creation_input_tokens,
            prompt_tokens=usage.prompt_tokens,
            total_tokens=usage.total_tokens,
        )


def summarize_trace(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate token usage, tool activity and compaction statistics."""

    summary: dict[str, Any] = {
        "agent_input_tokens": 0,
        "agent_output_tokens": 0,
        "summary_input_tokens": 0,
        "summary_output_tokens": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "tool_calls_started": 0,
        "permission_denials": 0,
        "microcompact_count": 0,
        "rolling_summary_count": 0,
        "microcompact_saved_chars": 0,
        "subagent_calls": 0,
        "turns": 0,
    }
    for ev in events:
        t = ev.get("type")
        if t == "llm_usage":
            kind = ev.get("call_kind", "agent")
            prefix = "agent" if kind == "agent" else "summary"
            summary[f"{prefix}_input_tokens"] += int(ev.get("prompt_tokens", 0))
            summary[f"{prefix}_output_tokens"] += int(ev.get("output_tokens", 0))
            summary["input_tokens"] += int(ev.get("prompt_tokens", 0))
            summary["output_tokens"] += int(ev.get("output_tokens", 0))
            summary["total_tokens"] += int(ev.get("total_tokens", 0))
            summary["llm_calls"] += 1
        elif t == "tool_call_started":
            summary["tool_calls_started"] += 1
        elif t == "tool_call_finished":
            summary["tool_calls"] += 1
            if ev.get("is_error"):
                summary["tool_errors"] += 1
        elif t == "permission_decision":
            if not ev.get("approved", False):
                summary["permission_denials"] += 1
        elif t == "compaction":
            if ev.get("kind") == "microcompact":
                summary["microcompact_count"] += 1
                summary["microcompact_saved_chars"] += int(ev.get("saved_chars", 0))
            elif ev.get("kind") == "rolling_summary":
                summary["rolling_summary_count"] += 1
        elif t == "subagent_started":
            summary["subagent_calls"] += 1
        elif t == "turn_started":
            summary["turns"] += 1

    # Tokens spent on the real task are agent calls; summary calls are compaction overhead.
    summary["task_input_tokens"] = summary["agent_input_tokens"]
    summary["all_input_tokens"] = summary["input_tokens"]
    return summary
