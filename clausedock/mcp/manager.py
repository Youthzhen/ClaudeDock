"""MCP manager: dynamic tool discovery and registration into the ToolRegistry."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from ..tools.base import FunctionTool, ToolContext, ToolResult
from ..tools.registry import ToolRegistry
from ..trace import TraceRecorder
from .client import MCPClient, MCPError, MCPServerConfig, load_mcp_configs

_SAFE_NAME = re.compile(r"[^a-zA-Z0-9_-]+")

_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
    "null": type(None),
}


def _sanitize(name: str) -> str:
    return _SAFE_NAME.sub("_", name).strip("_") or "tool"


def mcp_tool_name(server: str, tool: str) -> str:
    return f"mcp__{_sanitize(server)}__{_sanitize(tool)}"


def build_args_model(tool_key: str, schema: dict[str, Any] | None) -> type[BaseModel]:
    schema = schema or {}
    props: dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    fields: dict[str, Any] = {}
    for pname, pspec in props.items():
        pspec = pspec or {}
        base_type = _TYPE_MAP.get(pspec.get("type"), Any)
        desc = pspec.get("description", "")
        if pname in required:
            fields[pname] = (base_type, Field(..., description=desc))
        else:
            fields[pname] = (Optional[base_type], Field(default=None, description=desc))
    model_name = "MCP_" + _sanitize(tool_key) + "_Args"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="allow"),
        **fields,
    )


def _format_tool_result(result: dict[str, Any]) -> tuple[str, bool]:
    is_error = bool(result.get("isError", False))
    content = result.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            itype = item.get("type")
            if itype == "text":
                parts.append(str(item.get("text", "")))
            elif itype == "resource":
                resource = item.get("resource", {})
                parts.append(str(resource.get("text", resource.get("uri", ""))))
            else:
                parts.append(f"[{itype}] {item}")
    elif content is not None:
        parts.append(str(content))
    structured = result.get("structuredContent")
    if not parts and structured is not None:
        parts.append(str(structured))
    return "\n".join(p for p in parts if p != ""), is_error


class MCPManager:
    """Starts configured MCP servers and keeps registry tools in sync."""

    def __init__(
        self,
        registry: ToolRegistry,
        configs: list[MCPServerConfig],
        *,
        workspace: Path,
        tracer: TraceRecorder | None = None,
        on_tools_changed: Callable[[list[str]], None] | None = None,
    ):
        self.registry = registry
        self.configs = configs
        self.workspace = Path(workspace).resolve()
        self.tracer = tracer
        self.on_tools_changed = on_tools_changed
        self.clients: dict[str, MCPClient] = {}
        self.tools_by_server: dict[str, list[str]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._start_errors: dict[str, str] = {}

    @classmethod
    def from_workspace(
        cls,
        registry: ToolRegistry,
        workspace: Path,
        *,
        tracer: TraceRecorder | None = None,
    ) -> "MCPManager":
        return cls(registry, load_mcp_configs(workspace), workspace=workspace, tracer=tracer)

    async def start(self) -> None:
        for cfg in self.configs:
            self._locks[cfg.name] = asyncio.Lock()
            client = MCPClient(
                cfg,
                cwd=self.workspace,
                on_tools_changed=lambda name=cfg.name: self._schedule_refresh(name),
            )
            try:
                await client.start()
                self.clients[cfg.name] = client
                await self._discover(cfg.name, client)
            except Exception as exc:
                self._start_errors[cfg.name] = str(exc)
                if self.tracer is not None:
                    self.tracer.record(
                        "mcp_server_failed", server=cfg.name, error=str(exc)
                    )
                await client.close()

    def _schedule_refresh(self, server: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def runner() -> None:
            await asyncio.sleep(0)
            await self.refresh(server)

        loop.create_task(runner())

    async def refresh(self, server: str) -> None:
        client = self.clients.get(server)
        lock = self._locks.setdefault(server, asyncio.Lock())
        if client is None:
            return
        async with lock:
            try:
                await self._discover(server, client)
            except Exception as exc:
                if self.tracer is not None:
                    self.tracer.record("mcp_refresh_failed", server=server, error=str(exc))

    async def _discover(self, server: str, client: MCPClient) -> None:
        raw_tools = await client.list_tools()
        for old in self.tools_by_server.get(server, []):
            self.registry.unregister(old)
        registered: list[str] = []
        for raw in raw_tools:
            original = str(raw.get("name"))
            tool_name = mcp_tool_name(server, original)
            schema = raw.get("inputSchema") or {"type": "object", "properties": {}}
            model = build_args_model(f"{server}_{original}", schema)
            annotations = raw.get("annotations") or {}
            read_only = bool(annotations.get("readOnlyHint", False))
            description = raw.get("description") or f"MCP tool '{original}' from server '{server}'"

            async def handler(
                args: BaseModel,
                ctx: ToolContext,
                _client: MCPClient = client,
                _original: str = original,
                _server: str = server,
            ) -> ToolResult:
                payload = args.model_dump(exclude_none=True)
                try:
                    result = await _client.call_tool(_original, payload)
                except MCPError as exc:
                    return ToolResult(content=f"MCP error: {exc}", is_error=True)
                text, is_error = _format_tool_result(result)
                return ToolResult(
                    content=text or "(empty result)",
                    is_error=is_error,
                    metadata={"mcp_server": _server, "mcp_tool": _original},
                )

            tool = FunctionTool(
                name=tool_name,
                description=description,
                input_model=model,
                handler=handler,
                read_only=read_only,
                exclusive=not read_only,
                requires_approval=not read_only,
            )
            self.registry.register(tool, replace=True)
            registered.append(tool_name)
        self.tools_by_server[server] = registered
        if self.tracer is not None:
            self.tracer.record("mcp_tools_discovered", server=server, tools=registered)
        if self.on_tools_changed is not None:
            try:
                self.on_tools_changed(registered)
            except Exception:
                pass

    def all_tool_names(self) -> list[str]:
        names: list[str] = []
        for tools in self.tools_by_server.values():
            names.extend(tools)
        return names

    async def close(self) -> None:
        for name, client in list(self.clients.items()):
            await client.close()
            for tool_name in self.tools_by_server.get(name, []):
                self.registry.unregister(tool_name)
        self.clients.clear()
        self.tools_by_server.clear()
