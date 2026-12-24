"""Benchmark runner executing dataset tasks against an Agent configuration."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agent import Agent
from ..config import AgentConfig, ProviderConfig
from ..llm import AnthropicProvider, ScriptedLLM, turns_from_script
from ..mcp import MCPManager, MCPServerConfig
from ..tools import MemoryStore, PermissionManager, PermissionRule
from ..trace import TraceRecorder, summarize_trace
from .dataset import TaskSpec, load_tasks
from .verifier import TaskRunContext, verify_task

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TaskResult:
    id: str
    category: str
    category_name: str
    title: str
    passed: bool
    status: str
    elapsed_ms: int
    metrics: dict[str, Any] = field(default_factory=dict)
    verifiers: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    trace_id: str = ""
    workspace: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "category_name": self.category_name,
            "title": self.title,
            "passed": self.passed,
            "status": self.status,
            "elapsed_ms": self.elapsed_ms,
            "metrics": self.metrics,
            "verifiers": self.verifiers,
            "error": self.error,
            "trace_id": self.trace_id,
        }


class BenchmarkRunner:
    def __init__(
        self,
        *,
        provider: str = "fake",
        model: str | None = None,
        dataset_path: str | Path | None = None,
        keep_workspaces: bool = False,
        traces_dir: str | Path | None = None,
        mcp_demo: bool = True,
    ):
        if provider not in ("fake", "anthropic"):
            raise ValueError(f"unknown provider: {provider}")
        self.provider_kind = provider
        self.model = model
        self.tasks: list[TaskSpec] = load_tasks(dataset_path)
        self.keep_workspaces = keep_workspaces
        self.traces_dir = Path(traces_dir) if traces_dir else None
        self.mcp_demo = mcp_demo
        self._anthropic: AnthropicProvider | None = None

    def _get_anthropic(self) -> AnthropicProvider:
        if self._anthropic is None:
            cfg = ProviderConfig.from_env()
            if not cfg.api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set; real evaluation requires a Claude API key "
                    "(use --provider fake for an offline harness dry-run)."
                )
            if self.model:
                cfg.model = self.model
            self._anthropic = AnthropicProvider(cfg)
        return self._anthropic

    async def aclose(self) -> None:
        if self._anthropic is not None:
            await self._anthropic.aclose()
            self._anthropic = None

    def _provider_task(self, task: TaskSpec):
        if self.provider_kind == "fake":
            return ScriptedLLM(
                turns=turns_from_script(task.script),
                subagent_reply=task.subagent_reply,
            )
        return self._get_anthropic()

    async def run_task(self, task: TaskSpec, config: AgentConfig) -> TaskResult:
        tmp_root = Path(tempfile.mkdtemp(prefix=f"clausedock_eval_{task.id}_"))
        workspace = tmp_root / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        trace: TraceRecorder | None = None
        mcp_manager: MCPManager | None = None
        agent: Agent | None = None
        events: list[dict[str, Any]] = []
        result = None
        error: str | None = None
        elapsed_ms = 0
        try:
            for rel, content in task.files.items():
                target = workspace / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8", newline="\n")
            for gen in task.generated_files:
                rel = gen["path"]
                unit = str(gen.get("unit", "line\n"))
                repeat = int(gen.get("repeat", 1))
                target = workspace / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(unit * repeat, encoding="utf-8", newline="\n")

            config_run = config.copy()
            mode = task.permission_mode or config_run.permission_mode
            config_run.permission_mode = mode

            memory: MemoryStore | None = None
            if task.memory and config_run.enable_memory:
                memory = MemoryStore(workspace / ".clausedock" / "memory.jsonl")
                for item in task.memory:
                    memory.add(
                        str(item.get("content", "")),
                        tags=list(item.get("tags", []) or []),
                        source="seed",
                    )

            async def auto_approve(_request) -> bool:
                return True

            rules = [PermissionRule.from_dict(r) for r in task.permission_rules]
            permissions = PermissionManager(
                workspace=workspace,
                mode=mode,
                rules=rules,
                approval_handler=auto_approve,
                approval_timeout=10.0,
                session_id=f"eval-{task.id}",
            )

            trace_path = (
                self.traces_dir / f"{task.id}-{uuid.uuid4().hex[:6]}.jsonl"
                if self.traces_dir
                else None
            )
            trace = TraceRecorder(trace_id=f"{task.id}-{uuid.uuid4().hex[:6]}", output_path=trace_path)
            provider = self._provider_task(task)
            agent = Agent(
                provider=provider,
                workspace=workspace,
                config=config_run,
                permissions=permissions,
                memory=memory if config_run.enable_memory else None,
                tracer=trace,
                session_id=f"eval-{task.id}",
                on_event=events.append,
            )

            if task.use_mcp and config_run.enable_mcp and self.mcp_demo:
                cfg = MCPServerConfig(
                    name="demo",
                    command=[sys.executable, "-m", "clausedock.mcp.demo_server"],
                    env={"PYTHONPATH": str(REPO_ROOT)},
                )
                mcp_manager = MCPManager(
                    agent.registry, [cfg], workspace=workspace, tracer=trace
                )
                await mcp_manager.start()

            started = time.perf_counter()
            try:
                result = await agent.run(task.prompt, max_turns=task.max_turns)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                elapsed_ms = int((time.perf_counter() - started) * 1000)

            ctx = TaskRunContext(
                task=task,
                workspace=workspace,
                final_text=result.text if result else "",
                trace_events=list(trace.events),
                result=result,
                events=list(events),
            )
            verifier_results = await verify_task(ctx)
            verifier_dicts = [v.to_dict() for v in verifier_results]
            passed = (
                error is None
                and result is not None
                and result.status == "completed"
                and all(v.passed for v in verifier_results)
            )
            metrics = summarize_trace(trace.events)
            metrics["agent_turns"] = result.turns if result else 0
            metrics["agent_elapsed_ms"] = result.elapsed_ms if result else elapsed_ms
            status = result.status if result else "error"
            return TaskResult(
                id=task.id,
                category=task.category,
                category_name=task.category_name or task.category,
                title=task.title,
                passed=passed,
                status=status,
                elapsed_ms=elapsed_ms,
                metrics=metrics,
                verifiers=verifier_dicts,
                error=error,
                trace_id=trace.trace_id,
                workspace=str(workspace) if self.keep_workspaces else None,
            )
        finally:
            if mcp_manager is not None:
                try:
                    await mcp_manager.close()
                except Exception:
                    pass
            if trace is not None:
                trace.close()
            if not self.keep_workspaces:
                shutil.rmtree(tmp_root, ignore_errors=True)

    async def run_all(
        self, config: AgentConfig, tasks: list[TaskSpec] | None = None
    ) -> list[TaskResult]:
        results: list[TaskResult] = []
        for task in tasks if tasks is not None else self.tasks:
            results.append(await self.run_task(task, config))
        return results


def build_eval_base_config() -> AgentConfig:
    """Evaluation config: a 32k context budget so compaction is exercised by long tasks."""
    from ..config import ContextConfig

    return AgentConfig(
        permission_mode="default",
        context=ContextConfig(
            context_window=32_000,
            max_output_tokens=4_096,
            high_watermark=0.80,
            low_watermark=0.55,
            keep_recent_messages=6,
            keep_recent_tool_results=1,
        ),
    )
