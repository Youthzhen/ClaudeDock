from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel

from clausedock.agent.scheduler import ToolScheduler
from clausedock.agent.core import Agent
from clausedock.config import AgentConfig
from clausedock.llm import ScriptedLLM, ScriptedToolCall, ScriptedTurn
from clausedock.tools import (
    PermissionManager,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
)


class ReadArgs(BaseModel):
    path: str
    sleep: float = 0.05
    label: str = ""


class WriteArgs(BaseModel):
    path: str
    sleep: float = 0.05
    label: str = ""
    exclusive: bool = False


class RecordingReadTool(Tool):
    name = "SlowRead"
    description = "read"
    input_model = ReadArgs
    read_only = True

    def __init__(self, log):
        self.log = log

    def access_paths(self, args):
        return [args.path]

    async def run(self, args, ctx):
        self.log.append((args.label, "start", time.monotonic()))
        await asyncio.sleep(args.sleep)
        self.log.append((args.label, "end", time.monotonic()))
        return ToolResult(content=f"read:{args.label}")


class RecordingWriteTool(Tool):
    name = "SlowWrite"
    description = "write"
    input_model = WriteArgs
    read_only = False
    requires_approval = True

    def __init__(self, log):
        self.log = log

    def access_paths(self, args):
        return [args.path]

    async def run(self, args, ctx):
        self.log.append((args.label, "start", time.monotonic()))
        await asyncio.sleep(args.sleep)
        self.log.append((args.label, "end", time.monotonic()))
        return ToolResult(content=f"wrote:{args.label}")


class ExclusiveTool(RecordingWriteTool):
    name = "SlowExclusive"
    exclusive = True
    requires_approval = False


def _registry(log):
    reg = ToolRegistry()
    reg.register(RecordingReadTool(log))
    reg.register(RecordingWriteTool(log))
    reg.register(ExclusiveTool(log))
    return reg


async def test_read_only_tools_execute_early_and_in_parallel(workspace):
    log = []
    ctx = ToolContext(workspace=workspace)
    sched = ToolScheduler(_registry(log), ctx, parallel=True, early_exec=True)
    s1 = sched.register("c1", "SlowRead", {"path": "a.txt", "sleep": 0.08, "label": "r1"}, 0)
    await asyncio.sleep(0.01)
    assert s1.started and not sched._sealed
    s2 = sched.register("c2", "SlowRead", {"path": "b.txt", "sleep": 0.05, "label": "r2"}, 1)
    await asyncio.sleep(0.01)
    assert s2.started
    results = await sched.wait_all()
    assert [r.content for r in results] == ["read:r1", "read:r2"]
    starts = {label: ts for label, kind, ts in log if kind == "start"}
    ends = {label: ts for label, kind, ts in log if kind == "end"}
    assert starts["r2"] < ends["r1"], "read-only tools should overlap"


async def test_write_then_read_same_path_waits(workspace):
    log = []
    ctx = ToolContext(workspace=workspace)
    sched = ToolScheduler(_registry(log), ctx, parallel=True, early_exec=True)
    w = sched.register("w", "SlowWrite", {"path": "same.txt", "sleep": 0.06, "label": "w"}, 0)
    r = sched.register("r", "SlowRead", {"path": "same.txt", "sleep": 0.01, "label": "r"}, 1)
    await asyncio.sleep(0.02)
    assert not w.started and not r.started
    sched.seal()
    results = await sched.wait_all()
    assert [x.content for x in results] == ["wrote:w", "read:r"]
    assert [x[0] for x in log] == ["w", "w", "r", "r"]
    w_end = [ts for label, kind, ts in log if label == "w" and kind == "end"][0]
    r_start = [ts for label, kind, ts in log if label == "r" and kind == "start"][0]
    assert r_start >= w_end


async def test_disjoint_writes_run_in_parallel_after_seal(workspace):
    log = []
    ctx = ToolContext(workspace=workspace)
    sched = ToolScheduler(_registry(log), ctx, parallel=True, early_exec=True)
    sched.register("w1", "SlowWrite", {"path": "a.txt", "sleep": 0.1, "label": "w1"}, 0)
    sched.register("w2", "SlowWrite", {"path": "b.txt", "sleep": 0.01, "label": "w2"}, 1)
    await asyncio.sleep(0.01)
    assert log == []
    sched.seal()
    await sched.wait_all()
    w1_start = [ts for label, kind, ts in log if label == "w1" and kind == "start"][0]
    w2_start = [ts for label, kind, ts in log if label == "w2" and kind == "start"][0]
    w1_end = [ts for label, kind, ts in log if label == "w1" and kind == "end"][0]
    assert w2_start < w1_end and abs(w2_start - w1_start) < 0.03


async def test_exclusive_tool_is_a_barrier(workspace):
    log = []
    ctx = ToolContext(workspace=workspace)
    sched = ToolScheduler(_registry(log), ctx, parallel=True, early_exec=True)
    sched.register("e", "SlowExclusive", {"path": "x", "sleep": 0.05, "label": "e"}, 0)
    r = sched.register("r", "SlowRead", {"path": "unrelated.txt", "sleep": 0.01, "label": "r"}, 1)
    await asyncio.sleep(0.01)
    assert not r.started
    sched.seal()
    await sched.wait_all()
    assert [x[0] for x in log] == ["e", "e", "r", "r"]


async def test_serial_mode_runs_one_tool_at_a_time(workspace):
    log = []
    ctx = ToolContext(workspace=workspace)
    sched = ToolScheduler(_registry(log), ctx, parallel=False, early_exec=False)
    sched.register("a", "SlowRead", {"path": "a.txt", "sleep": 0.02, "label": "a"}, 0)
    sched.register("b", "SlowRead", {"path": "b.txt", "sleep": 0.02, "label": "b"}, 1)
    await asyncio.sleep(0.03)
    assert log == []
    sched.seal()
    await sched.wait_all()
    assert [x[0] for x in log] == ["a", "a", "b", "b"]


async def test_validation_error_becomes_error_result(workspace):
    log = []
    ctx = ToolContext(workspace=workspace)
    sched = ToolScheduler(_registry(log), ctx)
    state = sched.register("bad", "SlowRead", {"sleep": "not-a-float"}, 0)
    results = await sched.wait_all()
    assert state.finished and not state.started
    assert state.validation_error and "Invalid arguments" in state.validation_error
    assert results[0].is_error and results[0].metadata["stage"] == "validation"
    assert log == []

    unknown = sched.register("u", "NoSuchTool", {}, 1)
    assert unknown.validation_error and "not found" in unknown.validation_error


async def test_permission_denial_blocks_execution(workspace):
    log = []
    calls = []

    async def deny(_request):
        calls.append(_request.tool)
        return False

    perms = PermissionManager(workspace=workspace, mode="default", approval_handler=deny)
    ctx = ToolContext(workspace=workspace, permissions=perms)
    sched = ToolScheduler(_registry(log), ctx)
    sched.register("w", "SlowWrite", {"path": "a.txt", "sleep": 0.01, "label": "w"}, 0)
    results = await sched.wait_all()
    assert results[0].is_error and results[0].metadata["permission_denied"]
    assert log == [] and calls == ["SlowWrite"]


async def test_agent_streams_tool_early(workspace):
    (workspace / "a.txt").write_text("alpha-content", encoding="utf-8")
    (workspace / "b.txt").write_text("beta-content", encoding="utf-8")
    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ScriptedToolCall("Read", {"path": "a.txt"}),
                    ScriptedToolCall("Read", {"path": "b.txt"}),
                ]
            ),
            ScriptedTurn(text="两个文件都读完了"),
        ],
        tool_gap_delay=0.05,
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(permission_mode="bypassPermissions"),
        permissions=make_auto(workspace),
    )
    result = await agent.run("读取两个文件")
    assert result.text == "两个文件都读完了"
    assert result.status == "completed" and result.turns == 2
    starts = [e for e in agent.tracer.events if e["type"] == "tool_call_started"]
    assert len(starts) == 2
    assert any(e["early"] for e in starts), "first read-only tool should start before stream end"
    assert all(e["is_error"] is False for e in [x for x in agent.tracer.events if x["type"] == "tool_call_finished"])
    second_request = provider.requests[1]
    tool_results = [
        b for m in second_request["messages"] for b in m.tool_results()
    ]
    assert len(tool_results) == 2
    assert any("alpha-content" in b.content for b in tool_results)
    assert any("beta-content" in b.content for b in tool_results)


def make_auto(workspace):
    async def handler(_request):
        return True

    return PermissionManager(workspace=workspace, approval_handler=handler, session_id="test")
