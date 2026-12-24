"""Minimal MCP client over stdio with newline-delimited JSON-RPC 2.0."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MCP_PROTOCOL_VERSION = "2025-06-18"


class MCPError(RuntimeError):
    pass


@dataclass
class MCPServerConfig:
    name: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "MCPServerConfig":
        command = raw.get("command", "")
        args = list(raw.get("args", []) or [])
        if isinstance(command, str):
            cmd = [command, *args]
        else:
            cmd = [*command, *args]
        cmd = [sys.executable if part == "python" else part for part in cmd]
        return cls(
            name=name,
            command=cmd,
            env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
            cwd=raw.get("cwd"),
        )


def load_mcp_configs(workspace: str | Path) -> list[MCPServerConfig]:
    path = Path(workspace) / ".clausedock" / "mcp.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    servers = data.get("mcpServers") or data.get("servers") or {}
    configs: list[MCPServerConfig] = []
    for name, raw in servers.items():
        try:
            configs.append(MCPServerConfig.from_dict(name, raw))
        except Exception:
            continue
    return configs


class MCPClient:
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        cwd: Path | None = None,
        on_tools_changed: Callable[[], None] | None = None,
    ):
        self.config = config
        self.cwd = cwd
        self.on_tools_changed = on_tools_changed
        self._proc: asyncio.subprocess.Process | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self.stderr_lines: list[str] = []
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}
        self.closed = False

    async def start(self, *, timeout: float = 20.0) -> None:
        env = os.environ.copy()
        env.update(self.config.env)
        cwd = self.cwd
        if self.config.cwd:
            cwd = Path(self.config.cwd)
            if not cwd.is_absolute() and self.cwd is not None:
                cwd = self.cwd / cwd
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self.config.command,
                cwd=str(cwd) if cwd else None,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=8 * 1024 * 1024,
            )
        except Exception as exc:
            raise MCPError(f"failed to start MCP server '{self.config.name}': {exc}") from exc
        self._reader_task = asyncio.create_task(self._read_loop())
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        try:
            result = await self.request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "clausedock", "version": "0.1.0"},
                },
                timeout=timeout,
            )
            self.server_info = result.get("serverInfo", {}) if isinstance(result, dict) else {}
            self.capabilities = result.get("capabilities", {}) if isinstance(result, dict) else {}
            await self.notify("notifications/initialized", {})
        except Exception:
            await self.close()
            raise

    async def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.returncode is not None:
            raise MCPError(f"MCP server '{self.config.name}' is not running")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send(payload)

    async def request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0
    ) -> Any:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            await self._send(payload)
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise MCPError(
                f"MCP request '{method}' to '{self.config.name}' timed out after {timeout}s"
            ) from exc
        finally:
            self._pending.pop(req_id, None)

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if "id" in msg and ("result" in msg or "error" in msg):
                    fut = self._pending.get(msg["id"])
                    if fut is None or fut.done():
                        continue
                    if "error" in msg:
                        err = msg["error"] or {}
                        fut.set_exception(
                            MCPError(
                                f"MCP error {err.get('code')}: {err.get('message', 'unknown error')}"
                            )
                        )
                    else:
                        fut.set_result(msg.get("result"))
                elif "method" in msg:
                    method = msg.get("method")
                    if method == "notifications/tools/list_changed":
                        if self.on_tools_changed is not None:
                            try:
                                self.on_tools_changed()
                            except Exception:
                                pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail_pending(MCPError(f"MCP reader failed: {exc}"))
        finally:
            self._fail_pending(
                MCPError(
                    f"MCP server '{self.config.name}' closed the connection "
                    f"(exit={getattr(self._proc, 'returncode', None)})"
                )
            )

    async def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self.stderr_lines.append(text)
                    self.stderr_lines = self.stderr_lines[-40:]
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    def _fail_pending(self, exc: Exception) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self.request("tools/list", {})
        if isinstance(result, dict):
            tools = result.get("tools", [])
            if isinstance(tools, list):
                return [t for t in tools if isinstance(t, dict) and t.get("name")]
        return []

    async def call_tool(
        self, name: str, arguments: dict[str, Any], *, timeout: float = 120.0
    ) -> dict[str, Any]:
        result = await self.request(
            "tools/call", {"name": name, "arguments": arguments}, timeout=timeout
        )
        if not isinstance(result, dict):
            return {"content": [{"type": "text", "text": str(result)}], "isError": False}
        return result

    async def close(self) -> None:
        self.closed = True
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        self._reader_task = None
        self._stderr_task = None
        self._fail_pending(MCPError("MCP client closed"))
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    await proc.wait()
            self._proc = None
