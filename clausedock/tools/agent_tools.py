"""SubAgent delegation tool."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .base import Tool, ToolContext, ToolResult


class TaskToolInput(BaseModel):
    description: str = Field(description="Short (3-6 word) description of the subtask")
    prompt: str = Field(description="Complete, self-contained instructions for the subagent")
    allowed_tools: list[str] | None = Field(
        default=None,
        description="Optional whitelist of tool names the subagent may use",
    )


class SubAgentTool(Tool):
    name = "Task"
    description = (
        "Delegate a self-contained subtask to a subagent with its own context window. "
        "The subagent returns a concise final report."
    )
    input_model = TaskToolInput
    read_only = False
    exclusive = True
    requires_approval = False

    async def run(self, args: TaskToolInput, ctx: ToolContext) -> ToolResult:
        if ctx.subagent_runner is None:
            return ToolResult(
                content="Subagents are not enabled for this agent.", is_error=True
            )
        result = await ctx.subagent_runner(
            description=args.description,
            prompt=args.prompt,
            allowed_tools=args.allowed_tools,
        )
        return ToolResult(
            content=result.get("text", ""),
            metadata={
                "subagent_id": result.get("subagent_id"),
                "usage": result.get("usage", {}),
                "turns": result.get("turns"),
                "is_error": result.get("is_error", False),
            },
            is_error=bool(result.get("is_error", False)),
        )
