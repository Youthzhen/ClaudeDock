"""Tiny demo MCP stdio server used by tests, demos and the benchmark.

It speaks newline-delimited JSON-RPC 2.0 and implements initialize,
tools/list, tools/call and notifications/tools/list_changed.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import sys
from typing import Any

TOOLS: dict[str, dict[str, Any]] = {
    "add": {
        "name": "add",
        "description": "Add two integers and return the sum.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "first integer"},
                "b": {"type": "integer", "description": "second integer"},
            },
            "required": ["a", "b"],
        },
        "annotations": {"readOnlyHint": True},
    },
    "echo": {
        "name": "echo",
        "description": "Echo back the given text.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        "annotations": {"readOnlyHint": True},
    },
    "enable_extra_tool": {
        "name": "enable_extra_tool",
        "description": "Enable an extra tool and notify clients via tools/list_changed.",
        "inputSchema": {"type": "object", "properties": {}},
    },
}


async def _send(obj: dict[str, Any], lock: asyncio.Lock) -> None:
    async with lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()


async def _handle(msg: dict[str, Any], lock: asyncio.Lock) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        result = {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "clausedock-demo", "version": "0.1.0"},
        }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(TOOLS.values())}}

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        if name == "add":
            try:
                value = int(args["a"]) + int(args["b"])
            except Exception:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": "add requires integer a and b"}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": str(value)}], "isError": False},
            }
        if name == "echo":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(args.get("text", ""))}],
                    "isError": False,
                },
            }
        if name == "enable_extra_tool":
            if "get_server_time" not in TOOLS:
                TOOLS["get_server_time"] = {
                    "name": "get_server_time",
                    "description": "Return the server's current UTC time (ISO 8601).",
                    "inputSchema": {"type": "object", "properties": {}},
                    "annotations": {"readOnlyHint": True},
                }
            await _send(
                {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
                lock,
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": "extra tool enabled"}],
                    "isError": False,
                },
            }
        if name == "get_server_time":
            now = _dt.datetime.now(_dt.timezone.utc).isoformat()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": now}], "isError": False},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": f"unknown tool: {name}"},
        }

    if req_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"method not found: {method}"},
        }
    return None


async def main() -> None:
    lock = asyncio.Lock()
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            break
        text = line.strip()
        if not text:
            continue
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            continue
        try:
            response = await _handle(msg, lock)
        except Exception as exc:  # pragma: no cover
            if "id" in msg:
                response = {
                    "jsonrpc": "2.0",
                    "id": msg.get("id"),
                    "error": {"code": -32603, "message": str(exc)},
                }
            else:
                response = None
        if response is not None:
            await _send(response, lock)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
