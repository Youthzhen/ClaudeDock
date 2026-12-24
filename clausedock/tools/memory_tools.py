"""Long-term memory store backed by an append-only JSONL file."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .base import Tool, ToolContext, ToolResult

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> set[str]:
    tokens: set[str] = {w.lower() for w in _WORD_RE.findall(text)}
    for run in _CJK_RE.findall(text):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


class MemoryEntry(BaseModel):
    id: str
    content: str
    tags: list[str] = Field(default_factory=list)
    created_at: float
    source: str = "agent"


class MemoryStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[MemoryEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.path or not self.path.is_file():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                self.entries.append(MemoryEntry.model_validate_json(line))
            except Exception:
                continue

    def add(self, content: str, *, tags: list[str] | None = None, source: str = "agent") -> MemoryEntry:
        entry = MemoryEntry(
            id=uuid.uuid4().hex[:10],
            content=content.strip(),
            tags=[t.strip() for t in (tags or []) if t.strip()],
            created_at=time.time(),
            source=source,
        )
        self.entries.append(entry)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.model_dump(), ensure_ascii=False) + "\n")
        return entry

    def search(self, query: str, top_k: int = 5) -> list[tuple[MemoryEntry, float]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        now = time.time()
        scored: list[tuple[MemoryEntry, float]] = []
        for entry in self.entries:
            tokens = tokenize(entry.content + " " + " ".join(entry.tags))
            if not tokens:
                continue
            overlap = len(q_tokens & tokens) / len(q_tokens)
            if overlap <= 0:
                continue
            age_days = max(0.0, (now - entry.created_at) / 86_400)
            recency = math.exp(-age_days / 30.0) * 0.05
            tag_tokens = tokenize(" ".join(entry.tags))
            tag_bonus = 0.1 * len(q_tokens & tag_tokens) / len(q_tokens) if tag_tokens else 0.0
            score = round(overlap + recency + tag_bonus, 4)
            scored.append((entry, score))
        scored.sort(key=lambda pair: (pair[1], pair[0].created_at), reverse=True)
        return scored[:top_k]

    def all(self) -> list[MemoryEntry]:
        return list(self.entries)


def format_memories(matches: list[tuple[MemoryEntry, float]]) -> str:
    if not matches:
        return ""
    lines = ["<memories>"]
    for entry, score in matches:
        tags = f" tags={','.join(entry.tags)}" if entry.tags else ""
        lines.append(f"- [{entry.id}]{tags} {entry.content} (score={score})")
    lines.append("</memories>")
    return "\n".join(lines)


class MemorySaveInput(BaseModel):
    content: str = Field(description="Durable fact or preference to remember")
    tags: list[str] = Field(default_factory=list, description="Optional tags")


class MemorySaveTool(Tool):
    name = "MemorySave"
    description = "Save a durable fact or user preference into long-term memory."
    input_model = MemorySaveInput
    read_only = True  # memory file is not part of the code workspace

    async def run(self, args: MemorySaveInput, ctx: ToolContext) -> ToolResult:
        if ctx.memory is None:
            return ToolResult(content="Memory is not enabled.", is_error=True)
        entry = ctx.memory.add(args.content, tags=args.tags, source=f"session:{ctx.session_id}")
        if ctx.trace:
            ctx.trace.record("memory_saved", agent_id=ctx.agent_id, memory_id=entry.id)
        return ToolResult(content=f"Saved memory {entry.id}: {entry.content}", metadata={"id": entry.id})


class MemorySearchInput(BaseModel):
    query: str = Field(description="What to recall")
    top_k: int = Field(default=5, ge=1, le=20)


class MemorySearchTool(Tool):
    name = "MemorySearch"
    description = "Search long-term memory for relevant facts and preferences."
    input_model = MemorySearchInput
    read_only = True

    async def run(self, args: MemorySearchInput, ctx: ToolContext) -> ToolResult:
        if ctx.memory is None:
            return ToolResult(content="Memory is not enabled.", is_error=True)
        matches = ctx.memory.search(args.query, top_k=args.top_k)
        if not matches:
            return ToolResult(content="No relevant memories found.")
        lines = [f"[{e.id}] {e.content} (score={s})" for e, s in matches]
        return ToolResult(
            content="\n".join(lines),
            metadata={"count": len(matches), "ids": [e.id for e, _ in matches]},
        )
