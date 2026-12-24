"""Conflict-aware async tool scheduler.

Read-only tool calls are dispatched as soon as their JSON arguments are
complete (before the model finishes streaming), while writes/Bash/subagents
wait for the stream to finish. The scheduler tracks workspace paths per call
and blocks a tool while an earlier conflicting call is still in flight:

* read + read        -> always safe in parallel
* read + write       -> parallel only when their paths do not overlap
* write + write      -> parallel only when their paths do not overlap
* exclusive tools    -> never overlap with anything (shell, subagent, ...)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from ..models import PermissionDecision
from ..tools.base import Tool, ToolContext, ToolResult
from ..tools.registry import ToolNotFoundError, ToolRegistry, ToolValidationError


def _paths_overlap(a: list[Path], b: list[Path]) -> bool:
    for x in a:
        for y in b:
            if x == y or x in y.parents or y in x.parents:
                return True
    return False


@dataclass
class ToolCallState:
    order: int
    stream_index: int
    call_id: str
    tool_name: str
    raw_arguments: dict[str, Any]
    tool: Tool | None = None
    args: BaseModel | None = None
    validation_error: str | None = None
    started: bool = False
    finished: bool = False
    result: ToolResult | None = None
    started_at: float | None = None
    finished_at: float | None = None
    started_clock: float | None = None
    finished_clock: float | None = None
    paths: list[Path] = field(default_factory=list)
    permission: PermissionDecision | None = None
    task: asyncio.Task | None = None


class ToolScheduler:
    def __init__(
        self,
        registry: ToolRegistry,
        ctx: ToolContext,
        *,
        parallel: bool = True,
        early_exec: bool = True,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.registry = registry
        self.ctx = ctx
        self.parallel = parallel
        self.early_exec = early_exec
        self.on_event = on_event
        self.calls: list[ToolCallState] = []
        self._sealed = False
        self._closed = False

    # -- registration ------------------------------------------------------
    def register(self, call_id: str, name: str, arguments: dict[str, Any], stream_index: int) -> ToolCallState:
        state = ToolCallState(
            order=len(self.calls),
            stream_index=stream_index,
            call_id=call_id,
            tool_name=name,
            raw_arguments=arguments,
        )
        self.calls.append(state)
        try:
            tool, args = self.registry.validate(name, arguments)
            state.tool = tool
            state.args = args
            state.paths = self._resolve_access_paths(tool, args)
        except (ToolNotFoundError, ToolValidationError) as exc:
            state.validation_error = str(exc)
            state.finished = True
            state.result = ToolResult(
                content=f"Error: {exc}",
                is_error=True,
                metadata={"stage": "validation"},
            )
            if self.ctx.trace is not None:
                self.ctx.trace.record(
                    "tool_call_finished",
                    agent_id=self.ctx.agent_id,
                    call_id=call_id,
                    name=name,
                    is_error=True,
                    stage="validation",
                    error=str(exc),
                )
            if self.on_event:
                self.on_event(
                    {
                        "type": "tool_finished",
                        "call_id": call_id,
                        "name": name,
                        "is_error": True,
                        "preview": f"Error: {exc}",
                    }
                )
            return state

        if self.ctx.trace is not None:
            self.ctx.trace.record(
                "tool_call_ready",
                agent_id=self.ctx.agent_id,
                call_id=call_id,
                name=name,
                stream_index=stream_index,
                arguments=arguments,
            )
        self._pump()
        return state

    def _resolve_access_paths(self, tool: Tool, args: BaseModel) -> list[Path]:
        ws = self.ctx.workspace.resolve()
        out: list[Path] = []
        try:
            raw_paths = tool.access_paths(args)
        except Exception:
            raw_paths = []
        for raw in raw_paths:
            p = Path(raw).expanduser()
            if not p.is_absolute():
                p = ws / p
            try:
                out.append(p.resolve())
            except OSError:
                out.append(p)
        return out

    # -- scheduling --------------------------------------------------------
    def seal(self) -> None:
        self._sealed = True
        self._pump()

    def _blocked_by_earlier(self, state: ToolCallState) -> bool:
        for earlier in self.calls[: state.order]:
            if earlier is state or earlier.finished:
                continue
            if not self.parallel:
                return True
            e_tool, s_tool = earlier.tool, state.tool
            if e_tool is None or s_tool is None:
                continue
            if e_tool.exclusive or s_tool.exclusive:
                return True
            if e_tool.read_only and s_tool.read_only:
                continue
            if _paths_overlap(earlier.paths, state.paths):
                return True
        return False

    def _pump(self) -> None:
        if self._closed:
            return
        for state in self.calls:
            if state.started or state.finished or state.tool is None:
                continue
            if not self._sealed:
                if not (self.early_exec and state.tool.read_only and not state.tool.exclusive):
                    continue
            if self._blocked_by_earlier(state):
                continue
            self._start(state)

    def _start(self, state: ToolCallState) -> None:
        state.started = True
        state.started_at = time.time()
        state.started_clock = time.monotonic()
        active = [c.call_id for c in self.calls if c.started and not c.finished and c is not state]
        if self.ctx.trace is not None:
            self.ctx.trace.record(
                "tool_call_started",
                agent_id=self.ctx.agent_id,
                call_id=state.call_id,
                name=state.tool_name,
                stream_index=state.stream_index,
                early=not self._sealed,
                concurrent_with=active,
                parallel_enabled=self.parallel,
            )
        if self.on_event:
            self.on_event(
                {
                    "type": "tool_started",
                    "call_id": state.call_id,
                    "name": state.tool_name,
                    "early": not self._sealed,
                    "arguments": state.raw_arguments,
                }
            )
        state.task = asyncio.create_task(self._execute(state))

    async def _execute(self, state: ToolCallState) -> None:
        assert state.tool is not None and state.args is not None
        try:
            if self.ctx.permissions is not None:
                decision = await self.ctx.permissions.check(state.tool, state.args, self.ctx)
                state.permission = decision
                if not decision.approved:
                    state.result = ToolResult(
                        content=(
                            f"Permission denied for {state.tool_name}: {decision.reason}. "
                            "Do not retry the same action without changing approach or asking the user."
                        ),
                        is_error=True,
                        metadata={
                            "permission_denied": True,
                            "reason": decision.reason,
                            "request_id": decision.request_id,
                        },
                    )
                    return
            try:
                result = await state.tool.run(state.args, self.ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # tool bugs become error results for the model
                result = ToolResult(
                    content=f"Error executing {state.tool_name}: {exc}",
                    is_error=True,
                    metadata={"exception": type(exc).__name__},
                )
            if isinstance(result, str):
                result = ToolResult(content=result)
            state.result = result
        except asyncio.CancelledError:
            state.result = ToolResult(content="Tool execution cancelled.", is_error=True)
            raise
        finally:
            state.finished = True
            state.finished_at = time.time()
            state.finished_clock = time.monotonic()
            if self.ctx.trace is not None:
                duration_ms = (
                    int((state.finished_clock - state.started_clock) * 1000)
                    if state.started_clock is not None
                    else 0
                )
                preview = (state.result.content if state.result else "")[:500]
                self.ctx.trace.record(
                    "tool_call_finished",
                    agent_id=self.ctx.agent_id,
                    call_id=state.call_id,
                    name=state.tool_name,
                    is_error=bool(state.result.is_error) if state.result else True,
                    duration_ms=duration_ms,
                    preview=preview,
                    permission_denied=bool(
                        state.result and state.result.metadata.get("permission_denied")
                    ),
                )
            if self.on_event:
                self.on_event(
                    {
                        "type": "tool_finished",
                        "call_id": state.call_id,
                        "name": state.tool_name,
                        "is_error": bool(state.result.is_error) if state.result else True,
                        "preview": (state.result.content if state.result else "")[:300],
                    }
                )
            self._pump()

    async def wait_all(self) -> list[ToolResult]:
        self.seal()
        # New tasks can be launched from another task's finally block (_pump),
        # so keep awaiting until every call has finished.
        while True:
            pending = [
                s.task for s in self.calls if s.task is not None and not s.task.done()
            ]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)
        results: list[ToolResult] = []
        for state in self.calls:
            if state.result is not None:
                results.append(state.result)
            else:
                results.append(ToolResult(content="Tool was cancelled.", is_error=True))
        return results

    async def cancel(self) -> None:
        self._closed = True
        tasks = [s.task for s in self.calls if s.task is not None and not s.task.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for state in self.calls:
            if state.result is None:
                state.result = ToolResult(content="Tool execution cancelled.", is_error=True)
            state.finished = True
