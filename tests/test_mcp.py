from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from clausedock.mcp import MCPManager, MCPServerConfig
from clausedock.tools import ToolContext, ToolRegistry, ToolValidationError
from clausedock.trace import TraceRecorder

ROOT = Path(__file__).resolve().parents[1]


async def test_mcp_discovery_call_and_dynamic_refresh(workspace):
    registry = ToolRegistry()
    tracer = TraceRecorder()
    config = MCPServerConfig(
        name="demo",
        command=[sys.executable, "-m", "clausedock.mcp.demo_server"],
        env={"PYTHONPATH": str(ROOT)},
    )
    manager = MCPManager(registry, [config], workspace=workspace, tracer=tracer)
    await manager.start()
    try:
        names = set(registry.names())
        assert {
            "mcp__demo__add",
            "mcp__demo__echo",
            "mcp__demo__enable_extra_tool",
        } <= names
        assert "mcp__demo__get_server_time" not in names

        tool, args = registry.validate("mcp__demo__add", {"a": 2, "b": 40})
        assert tool.read_only is True  # readOnlyHint annotation
        ctx = ToolContext(workspace=workspace)
        result = await tool.run(args, ctx)
        assert not result.is_error and result.content == "42"

        _, echo_args = registry.validate("mcp__demo__echo", {"text": "你好 MCP"})
        assert (await registry.get("mcp__demo__echo").run(echo_args, ctx)).content == "你好 MCP"

        with pytest.raises(ToolValidationError):
            registry.validate("mcp__demo__add", {"a": "not-an-int", "b": 1})

        # A non read-only MCP tool requires approval metadata
        enable_tool = registry.require("mcp__demo__enable_extra_tool")
        assert enable_tool.read_only is False and enable_tool.requires_approval is True

        # Trigger notifications/tools/list_changed from the server
        _, enable_args = registry.validate("mcp__demo__enable_extra_tool", {})
        res = await enable_tool.run(enable_args, ctx)
        assert not res.is_error and "enabled" in res.content

        for _ in range(100):
            if "mcp__demo__get_server_time" in registry.names():
                break
            await asyncio.sleep(0.05)
        assert "mcp__demo__get_server_time" in registry.names()

        time_tool = registry.require("mcp__demo__get_server_time")
        _, time_args = registry.validate("mcp__demo__get_server_time", {})
        res = await time_tool.run(time_args, ctx)
        assert not res.is_error and "T" in res.content
        assert "mcp__demo__get_server_time" in manager.all_tool_names()
        discovered = [e for e in tracer.events if e["type"] == "mcp_tools_discovered"]
        assert len(discovered) >= 2
    finally:
        await manager.close()
    assert not any(n.startswith("mcp__demo__") for n in registry.names())


async def test_mcp_server_failure_is_isolated(workspace):
    registry = ToolRegistry()
    bad = MCPServerConfig(name="broken", command=[sys.executable, "-c", "import sys; sys.exit(2)"])
    manager = MCPManager(registry, [bad], workspace=workspace)
    await manager.start()
    assert manager.clients == {}
    assert "broken" in manager._start_errors
    await manager.close()
