"""Tool primitives shared by built-in tools, MCP tools and the scheduler."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from pydantic import BaseModel, Field

from ..models import ToolSpec
from ..trace import TraceRecorder

if TYPE_CHECKING:  # pragma: no cover
    from .memory_tools import MemoryStore
    from .permissions import PermissionManager
    from .skill_tools import SkillManager
    from .task_tools import TaskManager


class ToolExecutionError(RuntimeError):
    """A user-facing tool failure that should be reported back to the model."""


class ToolResult(BaseModel):
    content: str = ""
    is_error: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ToolContext:
    workspace: Path
    session_id: str = "default"
    agent_id: str = "main"
    permissions: "PermissionManager | None" = None
    tasks: "TaskManager | None" = None
    skills: "SkillManager | None" = None
    memory: "MemoryStore | None" = None
    subagent_runner: Callable[..., Awaitable[dict[str, Any]]] | None = None
    trace: TraceRecorder | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def for_subagent(self, agent_id: str) -> "ToolContext":
        return ToolContext(
            workspace=self.workspace,
            session_id=self.session_id,
            agent_id=agent_id,
            permissions=self.permissions,
            tasks=self.tasks,
            skills=self.skills,
            memory=self.memory,
            subagent_runner=None,
            trace=self.trace,
            extras=dict(self.extras),
        )


def resolve_path(workspace: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = workspace / p
    return p.resolve()


def ensure_inside_workspace(workspace: Path, raw: str) -> Path:
    ws = workspace.resolve()
    p = resolve_path(ws, raw)
    try:
        p.relative_to(ws)
    except ValueError as exc:
        raise ToolExecutionError(
            f"path {raw!r} escapes the workspace ({ws}); only workspace files are accessible"
        ) from exc
    return p


class Tool(ABC):
    """A registered tool with Pydantic-validated arguments.

    Concurrency metadata:
      * ``read_only``: no workspace mutation; can start before the model finishes streaming.
      * ``exclusive``: must not overlap with any other tool (e.g. shell or subagent).
      * ``requires_approval``: default permission policy asks the user.
    """

    name: str = ""
    description: str = ""
    input_model: type[BaseModel] = BaseModel
    read_only: bool = False
    exclusive: bool = False
    requires_approval: bool = False

    def spec(self) -> ToolSpec:
        schema = self.input_model.model_json_schema()
        schema.setdefault("type", "object")
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=schema,
            read_only=self.read_only,
        )

    def access_paths(self, args: BaseModel) -> list[str]:
        """Workspace-relative paths read or written by this call (for conflict checks)."""
        return []

    def summarize(self, args: BaseModel) -> str:
        raw = args.model_dump(exclude_none=True)
        text = ", ".join(f"{k}={v!r}" for k, v in raw.items())
        if len(text) > 160:
            text = text[:157] + "..."
        return f"{self.name}({text})"

    @abstractmethod
    async def run(self, args: Any, ctx: ToolContext) -> ToolResult:
        raise NotImplementedError


# A tool can also be implemented as a plain async function (used for MCP tools).
ToolHandler = Callable[[BaseModel, ToolContext], Awaitable[ToolResult]]


class FunctionTool(Tool):
    """Adapter for dynamically discovered tools (e.g. MCP)."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_model: type[BaseModel],
        handler: ToolHandler,
        read_only: bool = False,
        exclusive: bool | None = None,
        requires_approval: bool | None = None,
    ):
        self.name = name
        self.description = description
        self.input_model = input_model
        self.read_only = read_only
        self.exclusive = read_only is False if exclusive is None else exclusive
        self.requires_approval = (
            not read_only if requires_approval is None else requires_approval
        )
        self._handler = handler

    async def run(self, args: Any, ctx: ToolContext) -> ToolResult:
        return await self._handler(args, ctx)
