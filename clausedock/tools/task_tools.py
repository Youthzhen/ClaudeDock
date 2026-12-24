"""Session task state management tools."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .base import Tool, ToolContext, ToolResult

TaskStatus = Literal["pending", "in_progress", "completed"]


class TaskItem(BaseModel):
    id: str
    subject: str
    description: str = ""
    status: TaskStatus = "pending"
    created_at: float
    updated_at: float


class TaskManager:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._tasks: dict[str, TaskItem] = {}
        self._next_id = 1
        self._load()

    def _load(self) -> None:
        if self.path and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                for raw in data.get("tasks", []):
                    item = TaskItem.model_validate(raw)
                    self._tasks[item.id] = item
                self._next_id = max([int(t.id) for t in self._tasks.values()] or [0]) + 1
            except Exception:
                # Corrupt state file should not break a session.
                self._tasks = {}
                self._next_id = 1

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"tasks": [t.model_dump() for t in self._tasks.values()]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def create(self, subject: str, description: str = "") -> TaskItem:
        now = time.time()
        item = TaskItem(
            id=str(self._next_id),
            subject=subject,
            description=description,
            status="pending",
            created_at=now,
            updated_at=now,
        )
        self._next_id += 1
        self._tasks[item.id] = item
        self._save()
        return item

    def update(
        self,
        task_id: str,
        *,
        status: TaskStatus | None = None,
        subject: str | None = None,
        description: str | None = None,
    ) -> TaskItem:
        if task_id not in self._tasks:
            raise KeyError(f"task {task_id} not found")
        item = self._tasks[task_id]
        if status is not None:
            item.status = status
        if subject is not None:
            item.subject = subject
        if description is not None:
            item.description = description
        item.updated_at = time.time()
        self._save()
        return item

    def list_items(self, status: TaskStatus | None = None) -> list[TaskItem]:
        items = sorted(self._tasks.values(), key=lambda t: int(t.id) if t.id.isdigit() else 0)
        if status:
            items = [t for t in items if t.status == status]
        return items

    def snapshot(self) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.list_items()]

    def render(self) -> str:
        items = self.list_items()
        if not items:
            return "No tasks."
        lines = []
        for t in items:
            mark = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}[t.status]
            desc = f" - {t.description}" if t.description else ""
            lines.append(f"{mark} #{t.id} {t.subject}{desc}")
        return "\n".join(lines)


class TaskCreateInput(BaseModel):
    subject: str = Field(description="Short task title")
    description: str = Field(default="", description="Optional details")


class TaskCreateTool(Tool):
    name = "TaskCreate"
    description = "Add a task to the session's task list."
    input_model = TaskCreateInput

    async def run(self, args: TaskCreateInput, ctx: ToolContext) -> ToolResult:
        if ctx.tasks is None:
            return ToolResult(content="Task manager is not enabled.", is_error=True)
        item = ctx.tasks.create(args.subject, args.description)
        if ctx.trace:
            ctx.trace.record("task_created", agent_id=ctx.agent_id, task_id=item.id, subject=item.subject)
        return ToolResult(content=f"Created task #{item.id}: {item.subject}", metadata={"task_id": item.id})


class TaskUpdateInput(BaseModel):
    task_id: str = Field(description="Task id, e.g. '1'")
    status: TaskStatus | None = Field(default=None)
    subject: str | None = Field(default=None)
    description: str | None = Field(default=None)


class TaskUpdateTool(Tool):
    name = "TaskUpdate"
    description = "Update a task's status (pending / in_progress / completed) or text."
    input_model = TaskUpdateInput

    async def run(self, args: TaskUpdateInput, ctx: ToolContext) -> ToolResult:
        if ctx.tasks is None:
            return ToolResult(content="Task manager is not enabled.", is_error=True)
        try:
            item = ctx.tasks.update(
                args.task_id,
                status=args.status,
                subject=args.subject,
                description=args.description,
            )
        except KeyError as exc:
            return ToolResult(content=str(exc), is_error=True)
        if ctx.trace:
            ctx.trace.record(
                "task_updated",
                agent_id=ctx.agent_id,
                task_id=item.id,
                status=item.status,
            )
        return ToolResult(content=f"Updated task #{item.id}: {item.status} - {item.subject}")


class TaskListInput(BaseModel):
    status: TaskStatus | None = Field(default=None, description="Optional status filter")


class TaskListTool(Tool):
    name = "TaskList"
    description = "List the session's tasks and their statuses."
    input_model = TaskListInput
    read_only = True

    async def run(self, args: TaskListInput, ctx: ToolContext) -> ToolResult:
        if ctx.tasks is None:
            return ToolResult(content="Task manager is not enabled.", is_error=True)
        items = ctx.tasks.list_items(args.status)
        if not items:
            return ToolResult(content="No tasks.")
        lines = [f"#{t.id} [{t.status}] {t.subject}" for t in items]
        return ToolResult(content="\n".join(lines), metadata={"count": len(items)})
