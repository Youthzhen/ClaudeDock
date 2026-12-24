"""ReAct agent loop tying provider streaming, the tool scheduler and context compaction together."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import AgentConfig
from ..llm import BaseLLMProvider, LLMError, ScriptedLLM, collect_text
from ..models import (
    Message,
    TextDelta,
    ToolCallReady,
    ToolResultBlock,
    ToolSpec,
    Usage,
)
from ..tokens import estimate_text_tokens, estimate_tools_tokens
from ..tools import (
    BashTool,
    EditTool,
    GlobTool,
    GrepTool,
    MemorySearchTool,
    MemorySaveTool,
    MemoryStore,
    PermissionManager,
    ReadTool,
    SkillManager,
    SkillTool,
    SubAgentTool,
    TaskCreateTool,
    TaskListTool,
    TaskManager,
    TaskUpdateTool,
    ToolContext,
    ToolRegistry,
    WriteTool,
    format_memories,
)
from ..trace import TraceRecorder, summarize_trace
from .context import ContextManager, ExtractiveSummarizer, LLMSummarizer, Summarizer
from .scheduler import ToolScheduler

BASE_SYSTEM_PROMPT = """You are ClaudeDock, a local AI coding agent working inside the workspace: {workspace}

Operating principles:
- Use the provided tools to inspect files, search code and make changes. Never claim you changed a file unless a tool did it.
- Read a file before editing it; prefer Edit for targeted changes and Write for new files.
- When you have independent read-only tool calls, issue them together; they may run in parallel.
- Keep the final answer concise and factual: what changed, how it was verified, and anything unresolved.
- Respect permission denials and tool errors; adjust your approach instead of retrying the same denied action.
- Use MemorySave only for durable user preferences or project facts worth recalling later.
- Use the Task tool for self-contained research or implementation subtasks that would clutter your context.
"""


@dataclass
class AgentRunResult:
    text: str
    status: str
    turns: int
    usage: Usage
    trace_id: str
    run_id: str
    elapsed_ms: int
    trace_summary: dict[str, Any] = field(default_factory=dict)
    tasks: list[dict[str, Any]] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        *,
        provider: BaseLLMProvider,
        workspace: str | Path,
        config: AgentConfig | None = None,
        registry: ToolRegistry | None = None,
        permissions: PermissionManager | None = None,
        skills: SkillManager | None = None,
        memory: MemoryStore | None = None,
        tasks: TaskManager | None = None,
        tracer: TraceRecorder | None = None,
        session_id: str = "default",
        on_event: Callable[[dict[str, Any]], None] | None = None,
        summarizer: Summarizer | None = None,
        depth: int = 0,
        max_depth: int = 1,
        agent_id: str = "main",
    ):
        self.provider = provider
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.config = config or AgentConfig()
        self.session_id = session_id
        self.on_event = on_event
        self.depth = depth
        self.max_depth = max_depth
        self.agent_id = agent_id
        self.tracer = tracer or TraceRecorder()
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []
        if on_event:
            self._event_listeners.append(on_event)

        if registry is None:
            registry = ToolRegistry()
            for tool in (
                ReadTool(),
                WriteTool(),
                EditTool(),
                GlobTool(),
                GrepTool(),
                BashTool(),
            ):
                registry.register(tool)
            if self.config.enable_task_state:
                for tool in (TaskCreateTool(), TaskUpdateTool(), TaskListTool()):
                    registry.register(tool)
            if self.config.enable_skills:
                registry.register(SkillTool())
            if self.config.enable_memory:
                registry.register(MemorySaveTool())
                registry.register(MemorySearchTool())
            if self.config.enable_subagents and self.depth < self.max_depth:
                registry.register(SubAgentTool())
        self.registry = registry

        self.skills: SkillManager | None = None
        if self.config.enable_skills:
            if skills is None:
                builtin_dir = Path(__file__).resolve().parents[2] / "skills"
                skills = SkillManager(
                    [
                        builtin_dir,
                        self.workspace / ".clausedock" / "skills",
                        Path.home() / ".clausedock" / "skills",
                    ]
                )
            self.skills = skills

        self.memory: MemoryStore | None = None
        if self.config.enable_memory:
            self.memory = memory or MemoryStore(
                self.workspace / ".clausedock" / "memory.jsonl"
            )

        self.tasks: TaskManager | None = None
        if self.config.enable_task_state:
            self.tasks = tasks or TaskManager(
                self.workspace / ".clausedock" / "tasks" / f"{self.session_id}.json"
            )

        self.permissions = permissions or PermissionManager(
            workspace=self.workspace,
            mode=self.config.permission_mode,
            session_id=self.session_id,
        )

        if summarizer is None:
            if isinstance(provider, ScriptedLLM):
                summarizer = ExtractiveSummarizer()
            else:
                summarizer = LLMSummarizer(provider)
        self.context = ContextManager(
            self.config.context,
            summarizer=summarizer,
            trace=self.tracer,
            agent_id=self.agent_id,
            enable_microcompact=self.config.enable_microcompact,
            enable_rolling_summary=self.config.enable_rolling_summary,
        )
        self._subagent_counter = 0
        self._recalled_block = ""
        self._is_running = False

    # -- events ------------------------------------------------------------
    def add_event_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        self._event_listeners.append(listener)

    def _emit(self, event: dict[str, Any]) -> None:
        if "agent_id" not in event:
            event["agent_id"] = self.agent_id
        for listener in list(self._event_listeners):
            try:
                listener(event)
            except Exception:
                continue

    def _wrap_child_event(self, sub_id: str) -> Callable[[dict[str, Any]], None]:
        def forward(event: dict[str, Any]) -> None:
            payload = dict(event)
            payload["parent_agent_id"] = self.agent_id
            payload["agent_id"] = sub_id
            for listener in list(self._event_listeners):
                try:
                    listener(payload)
                except Exception:
                    continue

        return forward

    # -- tool context ------------------------------------------------------
    def _tool_context(self, agent_id: str | None = None) -> ToolContext:
        return ToolContext(
            workspace=self.workspace,
            session_id=self.session_id,
            agent_id=agent_id or self.agent_id,
            permissions=self.permissions,
            tasks=self.tasks,
            skills=self.skills,
            memory=self.memory,
            subagent_runner=(
                self._run_subagent
                if self.config.enable_subagents and self.depth < self.max_depth
                else None
            ),
            trace=self.tracer,
        )

    # -- prompt ------------------------------------------------------------
    def _build_system(self) -> str:
        parts = [BASE_SYSTEM_PROMPT.format(workspace=self.workspace)]
        if self.config.enable_skills and self.skills is not None:
            index = self.skills.index_text()
            if index:
                parts.append(index)
        summary = self.context.summary_prompt()
        if summary:
            parts.append(summary)
        if self._recalled_block:
            parts.append(
                "<recalled_memories>\n"
                "These long-term memories may be relevant. Use them when appropriate.\n"
                f"{self._recalled_block}\n</recalled_memories>"
            )
        return "\n\n".join(parts)

    # -- subagent ----------------------------------------------------------
    async def _run_subagent(
        self,
        *,
        description: str,
        prompt: str,
        allowed_tools: list[str] | None = None,
    ) -> dict[str, Any]:
        if self.depth >= self.max_depth:
            return {"text": "Subagent depth limit reached.", "is_error": True}
        self._subagent_counter += 1
        sub_id = f"{self.agent_id}:sub{self._subagent_counter}"
        self.tracer.record(
            "subagent_started",
            agent_id=self.agent_id,
            subagent_id=sub_id,
            description=description,
            prompt=prompt[:800],
            allowed_tools=allowed_tools,
        )
        self._emit(
            {
                "type": "subagent_started",
                "agent_id": self.agent_id,
                "subagent_id": sub_id,
                "description": description,
            }
        )

        child_registry = ToolRegistry()
        for tool in self.registry.tools():
            if tool.name == "Task":
                continue
            if allowed_tools is not None and tool.name not in allowed_tools:
                continue
            child_registry.register(tool)

        child_provider = self.provider.fork()
        child = Agent(
            provider=child_provider,
            workspace=self.workspace,
            config=self.config.copy(),
            registry=child_registry,
            permissions=self.permissions,
            skills=self.skills,
            memory=self.memory,
            tasks=self.tasks,
            tracer=self.tracer,
            session_id=self.session_id,
            on_event=self._wrap_child_event(sub_id),
            depth=self.depth + 1,
            max_depth=self.max_depth,
            agent_id=sub_id,
        )
        try:
            result = await child.run(prompt)
        except Exception as exc:
            self.tracer.record(
                "subagent_finished",
                agent_id=self.agent_id,
                subagent_id=sub_id,
                status="error",
                error=str(exc),
            )
            return {"text": f"Subagent failed: {exc}", "subagent_id": sub_id, "is_error": True}
        self.tracer.record(
            "subagent_finished",
            agent_id=self.agent_id,
            subagent_id=sub_id,
            status=result.status,
            turns=result.turns,
            elapsed_ms=result.elapsed_ms,
            text=result.text[:800],
        )
        self._emit(
            {
                "type": "subagent_finished",
                "agent_id": self.agent_id,
                "subagent_id": sub_id,
                "status": result.status,
                "text": result.text[:300],
            }
        )
        text = result.text
        if len(text) > 12_000:
            text = text[:12_000] + "\n... (subagent report truncated)"
        return {
            "text": text,
            "subagent_id": sub_id,
            "turns": result.turns,
            "usage": {
                "input_tokens": result.usage.prompt_tokens,
                "output_tokens": result.usage.output_tokens,
            },
            "is_error": result.status != "completed",
        }

    # -- main loop ---------------------------------------------------------
    async def run(
        self, prompt: str, *, max_turns: int | None = None, run_id: str | None = None
    ) -> AgentRunResult:
        if self._is_running:
            raise RuntimeError("Agent is already running; create a separate Agent per session")
        self._is_running = True
        run_id = run_id or uuid.uuid4().hex[:12]
        started_clock = time.monotonic()
        turn_limit = max_turns or self.config.max_turns
        usage_total = Usage()
        turns = 0
        final_text = ""
        status = "completed"

        self.context.append(Message.user(prompt))
        self._recalled_block = ""
        if self.config.enable_memory and self.memory is not None:
            matches = self.memory.search(prompt, top_k=5)
            self._recalled_block = format_memories(matches)
            self.tracer.record(
                "memory_recall",
                agent_id=self.agent_id,
                query=prompt[:300],
                ids=[e.id for e, _ in matches],
                scores=[s for _, s in matches],
            )

        self.tracer.record(
            "run_started",
            agent_id=self.agent_id,
            run_id=run_id,
            session_id=self.session_id,
            prompt=prompt[:1000],
            workspace=str(self.workspace),
            config={
                "parallel_tools": self.config.enable_parallel_tools,
                "early_exec": self.config.enable_early_exec,
                "microcompact": self.config.enable_microcompact,
                "rolling_summary": self.config.enable_rolling_summary,
                "skills": self.config.enable_skills,
                "memory": self.config.enable_memory,
                "subagents": self.config.enable_subagents,
            },
        )
        self._emit({"type": "run_started", "run_id": run_id, "session_id": self.session_id})

        try:
            while turns < turn_limit:
                turns += 1
                self.tracer.record("turn_started", agent_id=self.agent_id, turn=turns)
                self._emit({"type": "turn_started", "turn": turns})

                specs: list[ToolSpec] = self.registry.specs()
                system = self._build_system()
                extra_tokens = estimate_text_tokens(system) + estimate_tools_tokens(specs) + 16
                compaction_events = await self.context.maybe_compact(extra_tokens)
                for ev in compaction_events:
                    self._emit(
                        {
                            "type": "compaction",
                            "kind": ev.kind,
                            "before_tokens": ev.before_tokens,
                            "after_tokens": ev.after_tokens,
                        }
                    )
                if compaction_events:
                    system = self._build_system()

                scheduler: ToolScheduler | None = None
                tool_ctx = self._tool_context()
                done_event = None

                try:
                    async for ev in self.provider.stream(
                        system=system,
                        messages=list(self.context.messages),
                        tools=specs,
                    ):
                        if isinstance(ev, TextDelta):
                            self._emit({"type": "text_delta", "text": ev.text})
                        elif isinstance(ev, ToolCallReady):
                            if scheduler is None:
                                scheduler = ToolScheduler(
                                    self.registry,
                                    tool_ctx,
                                    parallel=self.config.enable_parallel_tools,
                                    early_exec=self.config.enable_early_exec,
                                    on_event=self._emit,
                                )
                            scheduler.register(ev.id, ev.name, ev.arguments, ev.index)
                        elif ev.type == "stream_done":
                            done_event = ev
                except asyncio.CancelledError:
                    if scheduler is not None:
                        await scheduler.cancel()
                    raise
                except Exception:
                    if scheduler is not None:
                        await scheduler.cancel()
                    raise

                if done_event is None:
                    raise LLMError("LLM stream ended without a stream_done event")

                assistant_message = done_event.message
                self.context.append(assistant_message)
                usage_total = usage_total + done_event.usage
                self.tracer.usage(
                    done_event.usage,
                    call_kind="agent",
                    agent_id=self.agent_id,
                    model=getattr(self.provider, "model", None),
                    turn=turns,
                )
                self._emit(
                    {
                        "type": "usage",
                        "turn": turns,
                        "prompt_tokens": done_event.usage.prompt_tokens,
                        "completion_tokens": done_event.usage.output_tokens,
                        "total_tokens": done_event.usage.total_tokens,
                    }
                )

                tool_uses = assistant_message.tool_uses()
                if not tool_uses:
                    final_text = assistant_message.text()
                    break

                if scheduler is None:
                    scheduler = ToolScheduler(
                        self.registry,
                        tool_ctx,
                        parallel=self.config.enable_parallel_tools,
                        early_exec=self.config.enable_early_exec,
                        on_event=self._emit,
                    )
                known_ids = {c.call_id for c in scheduler.calls}
                for idx, tu in enumerate(tool_uses):
                    if tu.id not in known_ids:
                        scheduler.register(tu.id, tu.name, tu.input, idx)

                results = await scheduler.wait_all()
                result_by_id = {
                    state.call_id: result
                    for state, result in zip(scheduler.calls, results)
                }
                blocks: list[ToolResultBlock] = []
                for tu in tool_uses:
                    res = result_by_id.get(tu.id)
                    if res is None:
                        res = ToolResultBlock(
                            tool_use_id=tu.id,
                            content=f"No result produced for tool {tu.name}",
                            is_error=True,
                        )
                        blocks.append(res)
                    else:
                        blocks.append(
                            ToolResultBlock(
                                tool_use_id=tu.id,
                                content=res.content,
                                is_error=res.is_error,
                            )
                        )
                self.context.append(Message.from_tool_results(blocks))

                if turns >= turn_limit:
                    status = "max_turns"
                    final_text = (
                        assistant_message.text()
                        or f"Reached the maximum number of turns ({turn_limit})."
                    )

            elapsed_ms = int((time.monotonic() - started_clock) * 1000)
            summary = summarize_trace(self.tracer.events)
            self.tracer.record(
                "run_finished",
                agent_id=self.agent_id,
                run_id=run_id,
                status=status,
                turns=turns,
                elapsed_ms=elapsed_ms,
                final_text=final_text[:2000],
                prompt_tokens=usage_total.prompt_tokens,
                completion_tokens=usage_total.output_tokens,
            )
            self._emit(
                {
                    "type": "run_finished",
                    "run_id": run_id,
                    "status": status,
                    "turns": turns,
                    "elapsed_ms": elapsed_ms,
                    "text": final_text,
                    "usage": {
                        "prompt_tokens": usage_total.prompt_tokens,
                        "completion_tokens": usage_total.output_tokens,
                        "total_tokens": usage_total.total_tokens,
                    },
                }
            )
            return AgentRunResult(
                text=final_text,
                status=status,
                turns=turns,
                usage=usage_total,
                trace_id=self.tracer.trace_id,
                run_id=run_id,
                elapsed_ms=elapsed_ms,
                trace_summary=summary,
                tasks=self.tasks.snapshot() if self.tasks else [],
            )
        except asyncio.CancelledError:
            self.tracer.record(
                "run_cancelled",
                agent_id=self.agent_id,
                run_id=run_id,
                turns=turns,
                elapsed_ms=int((time.monotonic() - started_clock) * 1000),
            )
            self._emit({"type": "run_cancelled", "run_id": run_id})
            raise
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - started_clock) * 1000)
            self.tracer.record(
                "run_error",
                agent_id=self.agent_id,
                run_id=run_id,
                error=str(exc),
                error_type=type(exc).__name__,
                elapsed_ms=elapsed_ms,
            )
            self._emit(
                {
                    "type": "run_error",
                    "run_id": run_id,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            )
            raise
        finally:
            self._is_running = False
