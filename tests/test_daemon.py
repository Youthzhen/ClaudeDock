from __future__ import annotations

import asyncio
import json

import pytest

from clausedock.config import AgentConfig
from clausedock.daemon import DaemonClient, DaemonServer, JsonRpcError
from clausedock.llm import ScriptedLLM, ScriptedToolCall, ScriptedTurn


def _write_then_done_factory():
    def factory():
        return ScriptedLLM(
            turns=[
                ScriptedTurn(
                    tool_calls=[
                        ScriptedToolCall(
                            "Write", {"path": "hello.txt", "content": "hi from daemon"}
                        )
                    ]
                ),
                ScriptedTurn(text="写入完成"),
            ]
        )

    return factory


async def _connect(server: DaemonServer) -> DaemonClient:
    client = DaemonClient("127.0.0.1", server.port)
    await client.connect()
    return client


async def _client_forgi(workspace, approval_timeout=5.0) -> DaemonServer:
    server = DaemonServer(
        workspace=workspace,
        port=0,
        provider_factory=_write_then_done_factory(),
        permission_mode="default",
        approval_timeout=approval_timeout,
        auto_load_mcp=False,
    )
    await server.start()
    return server


async def test_jsonrpc_basics_and_session_lifecycle(workspace):
    server = await _client_forgi(workspace)
    client = await _connect(server)
    try:
        assert (await client.ping())["pong"] is True
        init = await client.send_request("initialize")
        assert init["server"] == "clausedock" and init["capabilities"]["multiclient"]

        with pytest.raises(JsonRpcError) as excinfo:
            await client.send_request("does.not.exist")
        assert excinfo.value.code == -32601

        session = await client.create_session(title="demo")
        sid = session["id"]
        assert "Read" in session["tools"] and "Write" in session["tools"]
        attached = await client.attach(sid)
        assert attached["history"] == [] and attached["events"] == []
        assert len(await client.list_sessions()) == 1

        with pytest.raises(JsonRpcError) as excinfo:
            await client.send_request("session.prompt", {"session_id": "nope", "prompt": "hi"})
        assert excinfo.value.code == -32602

        # malformed JSON gets a -32700 parse error on a raw socket
        reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
        writer.write(b"{not json}\n")
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout=5)
        err = json.loads(line)
        assert err["error"]["code"] == -32700 and err["id"] is None
        writer.close()
        await writer.wait_closed()

        assert (await client.send_request("session.delete", {"session_id": sid}))["ok"] is True
        assert await client.list_sessions() == []
    finally:
        await client.close()
        await server.close()


async def test_multi_client_streaming_and_approval(workspace):
    server = await _client_forgi(workspace)
    client_a = await _connect(server)
    client_b = await _connect(server)
    try:
        session = await client_a.create_session(title="shared")
        sid = session["id"]
        await client_a.attach(sid)
        await client_b.attach(sid)

        resp = await client_a.prompt(sid, "写入 hello.txt")
        run_id = resp["run_id"]

        permission = await client_b.wait_for_event(sid, run_id=run_id, timeout=10)
        # B may first receive earlier events; wait specifically for the permission request.
        while permission["event"].get("type") != "permission_request":
            permission = await client_b.wait_for_event(sid, run_id=run_id, timeout=10)
        assert permission["event"]["tool"] == "Write"
        assert "Write(" in permission["event"]["summary"]
        assert not (workspace / "hello.txt").exists()

        await client_b.approve(sid, permission["event"]["request_id"], True)

        a_text, a_events = [], []
        while True:
            payload = await client_a.wait_for_event(sid, run_id=run_id, timeout=10)
            a_events.append(payload["event"])
            ev = payload["event"]
            if ev["type"] == "text_delta" and ev.get("agent_id") == "main":
                a_text.append(ev["text"])
            if ev["type"] in ("run_finished", "run_error", "run_cancelled"):
                break
        b_events = []
        while True:
            payload = await client_b.wait_for_event(sid, run_id=run_id, timeout=10)
            b_events.append(payload["event"])
            if payload["event"]["type"] in ("run_finished", "run_error", "run_cancelled"):
                break

        assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hi from daemon"
        assert "".join(a_text) == "写入完成"
        types_a = {e["type"] for e in a_events}
        assert {"permission_request", "tool_started", "tool_finished", "run_finished"} <= types_a
        assert "run_finished" in {e["type"] for e in b_events}
        assert any(e["type"] == "text_delta" for e in b_events)

        history = await client_a.history(sid)
        assert history["last_result"]["text"] == "写入完成"
        assert history["last_result"]["status"] == "completed"
        # replay returns recorded envelopes with monotonic seq
        replay = await client_a.attach(sid, since_seq=0)
        seqs = [env["seq"] for env in replay["events"]]
        assert seqs == sorted(seqs) and len(seqs) == len(set(seqs)) and len(seqs) >= len(a_events)

        # Second session: deny the write and verify it never happened
        (workspace / "hello.txt").unlink()
        session2 = await client_a.create_session(title="deny")
        sid2 = session2["id"]
        await client_a.attach(sid2)
        resp2 = await client_a.prompt(sid2, "写入 hello.txt")
        run2 = resp2["run_id"]
        while True:
            ev = (
                await client_a.wait_for_event(sid2, run_id=run2, timeout=10)
            )["event"]
            if ev["type"] == "permission_request":
                await client_a.approve(sid2, ev["request_id"], False)
                break
        while True:
            ev = (await client_a.wait_for_event(sid2, run_id=run2, timeout=10))["event"]
            if ev["type"] in ("run_finished", "run_error", "run_cancelled"):
                break
        assert not (workspace / "hello.txt").exists()
        hist2 = await client_a.history(sid2)
        joined = json.dumps(hist2["messages"], ensure_ascii=False)
        assert "Permission denied" in joined
    finally:
        await client_a.close()
        await client_b.close()
        await server.close()


async def test_session_busy_cancel_and_reuse(workspace):
    (workspace / "a.txt").write_text("a", encoding="utf-8")

    def factory():
        return ScriptedLLM(
            turns=[
                ScriptedTurn(
                    tool_calls=[
                        ScriptedToolCall("Read", {"path": "a.txt"}, args_deltas=40)
                    ]
                )
            ],
            chunk_delay=0.05,
        )

    server = DaemonServer(
        workspace=workspace,
        port=0,
        provider_factory=factory,
        permission_mode="bypassPermissions",
        auto_load_mcp=False,
    )
    await server.start()
    client = await _connect(server)
    try:
        session = await client.create_session()
        sid = session["id"]
        await client.attach(sid)
        run_id = (await client.prompt(sid, "读取"))["run_id"]

        with pytest.raises(JsonRpcError) as excinfo:
            await client.prompt(sid, "再来一次")
        assert excinfo.value.code == -32000 and "busy" in excinfo.value.message

        cancelled = await client.cancel(sid)
        assert cancelled["cancelled"] is True
        while True:
            ev = (await client.wait_for_event(sid, types={"run_cancelled"}, timeout=10))["event"]
            assert ev["type"] == "run_cancelled"
            break

        # After cancellation the session can accept a new run (provider falls back to final_reply)
        run2 = (await client.prompt(sid, "继续"))["run_id"]
        final = await client.wait_for_event(
            sid, run_id=run2, types={"run_finished"}, timeout=10
        )
        assert final["event"]["status"] == "completed"
    finally:
        await client.close()
        await server.close()


async def test_approval_timeout_denies_write(workspace):
    server = await _client_forgi(workspace, approval_timeout=0.2)
    client = await _connect(server)
    try:
        session = await client.create_session()
        sid = session["id"]
        await client.attach(sid)
        run_id = (await client.prompt(sid, "写入"))["run_id"]
        final = await client.wait_for_event(sid, run_id=run_id, types={"run_finished"}, timeout=10)
        assert final["event"]["status"] == "completed"
        assert not (workspace / "hello.txt").exists()
        hist = await client.history(sid)
        assert "Permission denied" in json.dumps(hist["messages"], ensure_ascii=False)
    finally:
        await client.close()
        await server.close()


async def test_config_factory_enables_tools_visibility(workspace):
    seen = {}

    def config_factory():
        return AgentConfig(permission_mode="default")

    def provider_factory():
        return ScriptedLLM(turns=[ScriptedTurn(text="ok")])

    server = DaemonServer(
        workspace=workspace,
        port=0,
        provider_factory=provider_factory,
        config_factory=config_factory,
        auto_load_mcp=False,
    )
    await server.start()
    client = await _connect(server)
    try:
        session = await client.create_session()
        seen["tools"] = set(session["tools"])
        assert {"Read", "Write", "Task", "Skill", "MemorySearch"} <= seen["tools"]
    finally:
        await client.close()
        await server.close()
