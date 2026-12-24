"""Asyncio TCP JSON-RPC daemon supporting multiple clients per session."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import __version__
from ..agent.core import Agent, AgentRunResult
from ..config import AgentConfig, ProviderConfig
from ..llm import AnthropicProvider, BaseLLMProvider
from ..mcp import MCPManager, MCPServerConfig, load_mcp_configs
from ..models import Message, PermissionRequest
from ..tools import PermissionManager
from ..trace import TraceRecorder
from .protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    SERVER_ERROR,
    JsonRpcError,
    make_error,
    make_notification,
    make_response,
    parse_line,
)


@dataclass
class SessionRecord:
    id: str
    title: str
    workspace: Path
    created_at: float
    agent: Agent | None = None
    mcp_manager: MCPManager | None = None
    tracer: TraceRecorder | None = None
    clients: set["JsonRpcConnection"] = field(default_factory=set)
    events: list[dict[str, Any]] = field(default_factory=list)
    next_seq: int = 1
    active_run_id: str | None = None
    active_run_task: asyncio.Task | None = None
    pending_permissions: dict[str, asyncio.Future[bool]] = field(default_factory=dict)
    last_result: AgentRunResult | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "workspace": str(self.workspace),
            "created_at": self.created_at,
            "active_run_id": self.active_run_id,
            "message_count": len(self.agent.context.messages) if self.agent else 0,
            "has_summary": bool(self.agent and self.agent.context.summary),
            "tasks": self.agent.tasks.snapshot() if self.agent and self.agent.tasks else [],
        }

    def emit_event(self, event: dict[str, Any]) -> None:
        envelope = {"seq": self.next_seq, "ts": round(time.time(), 6), "event": event}
        self.next_seq += 1
        self.events.append(envelope)
        if len(self.events) > 5000:
            self.events = self.events[-3000:]
        payload = {
            "session_id": self.id,
            "run_id": self.active_run_id,
            "envelope": envelope,
        }
        for conn in list(self.clients):
            conn.send_notification("session/event", payload)


class JsonRpcConnection:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, server: "DaemonServer"):
        self.reader = reader
        self.writer = writer
        self.server = server
        self.loop = asyncio.get_running_loop()
        self.outbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._writer_task: asyncio.Task | None = None
        self.closed = False

    def send(self, obj: dict[str, Any]) -> None:
        if not self.closed:
            self.outbox.put_nowait(obj)

    def send_result(self, req_id: Any, result: Any) -> None:
        self.send(make_response(req_id, result))

    def send_error(self, req_id: Any, code: int, message: str, data: Any = None) -> None:
        self.send(make_error(req_id, code, message, data))

    def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.send(make_notification(method, params))

    async def _writer_loop(self) -> None:
        try:
            while True:
                item = await self.outbox.get()
                if item is None:
                    break
                data = json.dumps(item, ensure_ascii=False, default=str) + "\n"
                self.writer.write(data.encode("utf-8"))
                await self.writer.drain()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass

    async def run(self) -> None:
        self._writer_task = asyncio.create_task(self._writer_loop())
        try:
            while True:
                try:
                    raw = await self.reader.readline()
                except (ConnectionError, OSError, ValueError):
                    break
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                await self._handle_line(text)
        finally:
            await self.close()

    async def _handle_line(self, text: str) -> None:
        req_id: Any = None
        is_request = False
        try:
            msg = parse_line(text)
            req_id = msg.get("id")
            is_request = "id" in msg
            if not is_request:
                # Notifications from clients are accepted and ignored.
                return
            await self.server.handle_request(self, msg)
        except JsonRpcError as exc:
            if is_request or exc.code == -32700:
                self.send_error(req_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # pragma: no cover - defensive
            if is_request:
                self.send_error(req_id, INTERNAL_ERROR, f"Internal error: {exc}")

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.server.remove_connection(self)
        try:
            self.outbox.put_nowait(None)
            if self._writer_task is not None:
                await asyncio.wait_for(self._writer_task, timeout=2.0)
        except Exception:
            if self._writer_task is not None and not self._writer_task.done():
                self._writer_task.cancel()
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass


class DaemonServer:
    def __init__(
        self,
        *,
        workspace: str | Path,
        host: str = "127.0.0.1",
        port: int = 8765,
        provider_factory: Callable[[], BaseLLMProvider] | None = None,
        config_factory: Callable[[], AgentConfig] | None = None,
        permission_mode: str = "default",
        approval_timeout: float = 300.0,
        trace_dir: str | Path | None = None,
        mcp_configs: list[MCPServerConfig] | None = None,
        auto_load_mcp: bool = True,
    ):
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.port = port
        self.provider_factory = provider_factory or (
            lambda: AnthropicProvider(ProviderConfig.from_env())
        )
        self.config_factory = config_factory
        self.permission_mode = permission_mode
        self.approval_timeout = approval_timeout
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.mcp_configs = mcp_configs
        self.auto_load_mcp = auto_load_mcp
        self.sessions: dict[str, SessionRecord] = {}
        self.connections: set[JsonRpcConnection] = set()
        self._server: asyncio.AbstractServer | None = None
        self._closed = False

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._handle_connection, self.host, self.port, limit=8 * 1024 * 1024
        )
        sockets = self._server.sockets or []
        if sockets:
            self.port = sockets[0].getsockname()[1]

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
        for conn in list(self.connections):
            await conn.close()
        for record in list(self.sessions.values()):
            await self._cleanup_session(record)
        self.sessions.clear()

    async def _cleanup_session(self, record: SessionRecord) -> None:
        if record.active_run_task is not None and not record.active_run_task.done():
            record.active_run_task.cancel()
            with contextlib.suppress(Exception):
                await record.active_run_task
        for fut in record.pending_permissions.values():
            if not fut.done():
                fut.set_result(False)
        record.pending_permissions.clear()
        if record.mcp_manager is not None:
            with contextlib.suppress(Exception):
                await record.mcp_manager.close()
        if record.tracer is not None:
            record.tracer.close()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        conn = JsonRpcConnection(reader, writer, self)
        self.connections.add(conn)
        try:
            await conn.run()
        finally:
            self.connections.discard(conn)

    def remove_connection(self, conn: JsonRpcConnection) -> None:
        for record in self.sessions.values():
            record.clients.discard(conn)

    # -- session helpers ---------------------------------------------------
    def _config_for_session(self) -> AgentConfig:
        if self.config_factory is not None:
            cfg = self.config_factory()
        else:
            cfg = AgentConfig(permission_mode=self.permission_mode)
        cfg.permission_mode = cfg.permission_mode or self.permission_mode
        return cfg

    async def create_session(self, title: str = "", session_id: str | None = None) -> SessionRecord:
        sid = session_id or uuid.uuid4().hex[:12]
        if sid in self.sessions:
            raise JsonRpcError(SERVER_ERROR, f"session '{sid}' already exists")
        config = self._config_for_session()
        record = SessionRecord(
            id=sid,
            title=title or f"session-{sid[:6]}",
            workspace=self.workspace,
            created_at=time.time(),
        )

        async def approval_handler(req: PermissionRequest) -> bool:
            return await self._request_approval(record, req)

        permissions = PermissionManager(
            workspace=self.workspace,
            mode=config.permission_mode,
            approval_handler=approval_handler,
            approval_timeout=self.approval_timeout,
            session_id=sid,
        )
        tracer = TraceRecorder(
            output_path=(
                self.trace_dir / f"{sid}-{int(time.time() * 1000)}.jsonl"
                if self.trace_dir
                else None
            )
        )
        provider = self.provider_factory()
        agent = Agent(
            provider=provider,
            workspace=self.workspace,
            config=config,
            permissions=permissions,
            tracer=tracer,
            session_id=sid,
            on_event=lambda event: record.emit_event(event),
        )
        record.agent = agent
        record.tracer = tracer

        if config.enable_mcp:
            configs = (
                self.mcp_configs
                if self.mcp_configs is not None
                else (load_mcp_configs(self.workspace) if self.auto_load_mcp else [])
            )
            if configs:
                manager = MCPManager(
                    agent.registry,
                    configs,
                    workspace=self.workspace,
                    tracer=tracer,
                )
                await manager.start()
                record.mcp_manager = manager

        self.sessions[sid] = record
        return record

    async def _request_approval(self, record: SessionRecord, req: PermissionRequest) -> bool:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        record.pending_permissions[req.id] = fut
        record.emit_event(
            {
                "type": "permission_request",
                "request_id": req.id,
                "tool": req.tool,
                "summary": req.summary,
                "arguments": req.arguments,
                "read_only": req.read_only,
            }
        )
        try:
            return await asyncio.wait_for(fut, timeout=self.approval_timeout + 1.0)
        finally:
            record.pending_permissions.pop(req.id, None)

    def _require_session(self, params: dict[str, Any]) -> SessionRecord:
        sid = params.get("session_id")
        if not isinstance(sid, str) or sid not in self.sessions:
            raise JsonRpcError(INVALID_PARAMS, f"unknown session_id: {sid!r}")
        return self.sessions[sid]

    # -- request dispatch --------------------------------------------------
    async def handle_request(self, conn: JsonRpcConnection, msg: dict[str, Any]) -> None:
        method = msg["method"]
        params = msg.get("params") or {}
        if isinstance(params, list):
            raise JsonRpcError(INVALID_PARAMS, "params must be an object")
        req_id = msg.get("id")
        handler = self._methods().get(method)
        if handler is None:
            raise JsonRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")
        result = await handler(conn, params)
        conn.send_result(req_id, result)

    def _methods(self) -> dict[str, Callable[..., Any]]:
        return {
            "ping": self._rpc_ping,
            "initialize": self._rpc_initialize,
            "session.create": self._rpc_session_create,
            "session.list": self._rpc_session_list,
            "session.attach": self._rpc_session_attach,
            "session.detach": self._rpc_session_detach,
            "session.prompt": self._rpc_session_prompt,
            "session.cancel": self._rpc_session_cancel,
            "session.approve": self._rpc_session_approve,
            "session.history": self._rpc_session_history,
            "session.delete": self._rpc_session_delete,
        }

    async def _rpc_ping(self, conn: JsonRpcConnection, params: dict[str, Any]) -> dict[str, Any]:
        return {"pong": True, "time": time.time(), "server": "clausedock", "version": __version__}

    async def _rpc_initialize(self, conn: JsonRpcConnection, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "server": "clausedock",
            "version": __version__,
            "protocol": "2.0",
            "capabilities": {
                "sessions": True,
                "streaming": True,
                "permissions": True,
                "multiclient": True,
            },
        }

    async def _rpc_session_create(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = await self.create_session(
            title=str(params.get("title", "")),
            session_id=params.get("session_id"),
        )
        record.clients.add(conn)
        result = record.summary()
        result["tools"] = record.agent.registry.names() if record.agent else []
        result["mcp_tools"] = record.mcp_manager.all_tool_names() if record.mcp_manager else []
        return result

    async def _rpc_session_list(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        return {"sessions": [r.summary() for r in self.sessions.values()]}

    async def _rpc_session_attach(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        record.clients.add(conn)
        replay: list[dict[str, Any]] = []
        if params.get("replay") or params.get("since_seq") is not None:
            since = int(params.get("since_seq", 0) or 0)
            replay = [env for env in record.events if env["seq"] > since]
        assert record.agent is not None
        return {
            "session": record.summary(),
            "history": [m.model_dump(mode="json") for m in record.agent.context.messages],
            "summary": record.agent.context.summary,
            "tasks": record.agent.tasks.snapshot() if record.agent.tasks else [],
            "events": replay,
        }

    async def _rpc_session_detach(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        record.clients.discard(conn)
        return {"ok": True}

    async def _rpc_session_prompt(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise JsonRpcError(INVALID_PARAMS, "prompt must be a non-empty string")
        assert record.agent is not None
        if record.active_run_task is not None and not record.active_run_task.done():
            raise JsonRpcError(SERVER_ERROR, "session is busy with another run")
        run_id = uuid.uuid4().hex[:12]
        record.active_run_id = run_id
        record.lock = asyncio.Lock()
        record.clients.add(conn)
        record.active_run_task = asyncio.create_task(
            self._run_prompt(record, run_id, prompt)
        )
        return {"run_id": run_id, "session_id": record.id}

    async def _run_prompt(self, record: SessionRecord, run_id: str, prompt: str) -> None:
        assert record.agent is not None
        try:
            record.last_result = await record.agent.run(prompt, run_id=run_id)
        except asyncio.CancelledError:
            pass
        except Exception:
            # Agent.run already emitted a run_error event and trace record.
            pass
        finally:
            if record.active_run_id == run_id:
                record.active_run_id = None
                record.active_run_task = None

    async def _rpc_session_cancel(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        task = record.active_run_task
        if task is None or task.done():
            return {"cancelled": False}
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        return {"cancelled": True}

    async def _rpc_session_approve(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        request_id = params.get("request_id")
        if not isinstance(request_id, str):
            raise JsonRpcError(INVALID_PARAMS, "request_id is required")
        fut = record.pending_permissions.get(request_id)
        if fut is None or fut.done():
            raise JsonRpcError(SERVER_ERROR, f"no pending permission request: {request_id}")
        approved = bool(params.get("approved", False))
        fut.set_result(approved)
        return {"ok": True, "request_id": request_id, "approved": approved}

    async def _rpc_session_history(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        assert record.agent is not None
        result = record.last_result
        return {
            "session_id": record.id,
            "messages": [m.model_dump(mode="json") for m in record.agent.context.messages],
            "summary": record.agent.context.summary,
            "tasks": record.agent.tasks.snapshot() if record.agent.tasks else [],
            "last_result": (
                {
                    "text": result.text,
                    "status": result.status,
                    "turns": result.turns,
                    "elapsed_ms": result.elapsed_ms,
                    "usage": {
                        "input_tokens": result.usage.prompt_tokens,
                        "output_tokens": result.usage.output_tokens,
                    },
                }
                if result
                else None
            ),
            "next_seq": record.next_seq,
        }

    async def _rpc_session_delete(
        self, conn: JsonRpcConnection, params: dict[str, Any]
    ) -> dict[str, Any]:
        record = self._require_session(params)
        await self._cleanup_session(record)
        self.sessions.pop(record.id, None)
        return {"ok": True}
