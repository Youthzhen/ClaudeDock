"""Async JSON-RPC client for the ClaudeDock daemon."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from .protocol import JsonRpcError, PARSE_ERROR


class DaemonConnectionError(RuntimeError):
    pass


class DaemonClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.host = host
        self.port = port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._listeners: list[Callable[[str, dict[str, Any]], None]] = []
        self.notifications: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self.closed = False

    async def connect(self, timeout: float = 10.0) -> "DaemonClient":
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, limit=8 * 1024 * 1024),
            timeout=timeout,
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        return self

    def add_listener(self, listener: Callable[[str, dict[str, Any]], None]) -> None:
        self._listeners.append(listener)

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                raw = await self._reader.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").strip()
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
                            JsonRpcError(
                                int(err.get("code", PARSE_ERROR)),
                                str(err.get("message", "unknown error")),
                                err.get("data"),
                            )
                        )
                    else:
                        fut.set_result(msg.get("result"))
                elif "method" in msg:
                    method = str(msg["method"])
                    params = msg.get("params") or {}
                    self.notifications.put_nowait((method, params))
                    for listener in list(self._listeners):
                        try:
                            listener(method, params)
                        except Exception:
                            continue
        except asyncio.CancelledError:
            raise
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(DaemonConnectionError("daemon connection closed"))
            self._pending.clear()

    async def send_request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0
    ) -> Any:
        if self._writer is None or self.closed:
            raise DaemonConnectionError("client is not connected")
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            async with self._write_lock:
                self._writer.write(data)
                await self._writer.drain()
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(req_id, None)

    # convenience wrappers -------------------------------------------------
    async def ping(self) -> dict[str, Any]:
        return await self.send_request("ping")

    async def create_session(self, title: str = "") -> dict[str, Any]:
        return await self.send_request("session.create", {"title": title})

    async def list_sessions(self) -> list[dict[str, Any]]:
        res = await self.send_request("session.list")
        return res.get("sessions", [])

    async def attach(self, session_id: str, *, since_seq: int | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"session_id": session_id}
        if since_seq is not None:
            params["since_seq"] = since_seq
        return await self.send_request("session.attach", params)

    async def prompt(self, session_id: str, prompt: str) -> dict[str, Any]:
        return await self.send_request("session.prompt", {"session_id": session_id, "prompt": prompt})

    async def cancel(self, session_id: str) -> dict[str, Any]:
        return await self.send_request("session.cancel", {"session_id": session_id})

    async def approve(self, session_id: str, request_id: str, approved: bool) -> dict[str, Any]:
        return await self.send_request(
            "session.approve",
            {"session_id": session_id, "request_id": request_id, "approved": approved},
        )

    async def history(self, session_id: str) -> dict[str, Any]:
        return await self.send_request("session.history", {"session_id": session_id})

    async def wait_for_event(
        self,
        session_id: str,
        *,
        run_id: str | None = None,
        types: set[str] | None = None,
        timeout: float | None = 60.0,
    ) -> dict[str, Any]:
        """Wait for the next session/event notification matching the filters."""
        async def _next() -> dict[str, Any]:
            while True:
                method, params = await self.notifications.get()
                if method != "session/event":
                    continue
                if params.get("session_id") != session_id:
                    continue
                if run_id is not None and params.get("run_id") != run_id:
                    continue
                envelope = params.get("envelope") or {}
                event = envelope.get("event") or {}
                if types is not None and event.get("type") not in types:
                    continue
                payload = dict(params)
                payload["event"] = event
                return payload

        if timeout is None:
            return await _next()
        return await asyncio.wait_for(_next(), timeout=timeout)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass
        self._writer = None
        self._reader = None
