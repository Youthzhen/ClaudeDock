"""Command line entry point: daemon, chat, one-shot run, sessions, TUI and eval."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any

from .. import __version__
from ..agent import Agent
from ..config import AgentConfig, ProviderConfig
from ..daemon import DaemonClient, DaemonServer
from ..llm import AnthropicProvider, BaseLLMProvider, ScriptedLLM


def _parse_hostport(value: str) -> tuple[str, int]:
    if ":" in value:
        host, port = value.rsplit(":", 1)
        return host or "127.0.0.1", int(port)
    return value, 8765


def _provider_factory(provider_name: str, model: str | None):
    def factory() -> BaseLLMProvider:
        if provider_name == "fake":
            return ScriptedLLM(
                turns=[],
                final_reply=(
                    "（离线演示模式）ClaudeDock 已收到任务。设置 ANTHROPIC_API_KEY 并使用 "
                    "--provider anthropic 即可调用真实 Claude 模型。"
                ),
            )
        cfg = ProviderConfig.from_env()
        if model:
            cfg.model = model
        return AnthropicProvider(cfg)

    return factory


def _config_factory(permission_mode: str):
    def factory() -> AgentConfig:
        return AgentConfig(permission_mode=permission_mode)

    return factory


async def _open_client(args: argparse.Namespace) -> tuple[DaemonClient, DaemonServer | None]:
    connect = getattr(args, "connect", None)
    if connect:
        host, port = _parse_hostport(connect)
        client = DaemonClient(host, port)
        await client.connect()
        return client, None
    server = DaemonServer(
        workspace=getattr(args, "workspace", os.getcwd()),
        host="127.0.0.1",
        port=0,
        provider_factory=_provider_factory(
            getattr(args, "provider", "anthropic"), getattr(args, "model", None)
        ),
        config_factory=_config_factory(getattr(args, "permission_mode", "default")),
        permission_mode=getattr(args, "permission_mode", "default"),
        trace_dir=getattr(args, "trace_dir", None),
        approval_timeout=getattr(args, "approval_timeout", 300.0),
    )
    await server.start()
    client = DaemonClient("127.0.0.1", server.port)
    await client.connect()
    return client, server


def _install_approval_ui(client: DaemonClient, session_id: str, run_id: str, interactive: bool) -> None:
    async def ask(request: dict[str, Any]) -> None:
        summary = request.get("summary", request.get("tool", ""))
        approved = False
        if interactive and sys.stdin.isatty():
            try:
                answer = await asyncio.to_thread(
                    input, f"\n允许执行 {summary} ? [y/N] "
                )
                approved = answer.strip().lower() in ("y", "yes")
            except (EOFError, KeyboardInterrupt):
                approved = False
        elif not sys.stdin.isatty():
            approved = False
        else:
            approved = False
        try:
            await client.approve(session_id, str(request.get("request_id")), approved)
        except Exception:
            pass
        print(f"\n[permission] {summary} -> {'approved' if approved else 'denied'}", file=sys.stderr)

    current_run = {"run_id": run_id}

    def listener(method: str, params: dict[str, Any]) -> None:
        if method != "session/event":
            return
        if params.get("session_id") != session_id:
            return
        event = (params.get("envelope") or {}).get("event") or {}
        if event.get("type") == "permission_request" and params.get("run_id") == current_run["run_id"]:
            asyncio.get_running_loop().create_task(ask(event))

    client.add_listener(listener)


async def _run_turn(
    client: DaemonClient,
    session_id: str,
    prompt: str,
    *,
    interactive: bool,
    timeout: float = 900.0,
) -> dict[str, Any]:
    response = await client.prompt(session_id, prompt)
    run_id = response["run_id"]
    _install_approval_ui(client, session_id, run_id, interactive)
    while True:
        payload = await client.wait_for_event(session_id, run_id=run_id, timeout=timeout)
        event = payload["event"]
        etype = event.get("type")
        agent_id = event.get("agent_id", "main")
        if etype == "text_delta":
            if agent_id == "main":
                print(event.get("text", ""), end="", flush=True)
        elif etype == "tool_started":
            if agent_id == "main":
                print(
                    f"\n[tool] {event.get('name')}"
                    f"{' (early)' if event.get('early') else ''}",
                    file=sys.stderr,
                    flush=True,
                )
        elif etype == "tool_finished":
            if agent_id == "main":
                status = "ERROR" if event.get("is_error") else "ok"
                line = f"[tool] {event.get('name')} {status}"
                if event.get("is_error"):
                    preview = str(event.get("preview", "")).replace("\n", " ")[:200]
                    line += f": {preview}"
                print(line, file=sys.stderr, flush=True)
        elif etype == "compaction":
            print(
                f"\n[context] {event.get('kind')}: "
                f"{event.get('before_tokens')} -> {event.get('after_tokens')} tokens",
                file=sys.stderr,
                flush=True,
            )
        elif etype in ("subagent_started", "subagent_finished"):
            print(
                f"\n[subagent] {etype.split('_')[1]} {event.get('subagent_id', '')} "
                f"{event.get('description', '')}",
                file=sys.stderr,
                flush=True,
            )
        elif etype == "compaction_permission":
            pass
        elif etype == "run_finished":
            print()
            usage = event.get("usage") or {}
            print(
                f"[done] status={event.get('status')} turns={event.get('turns')} "
                f"elapsed={event.get('elapsed_ms')}ms "
                f"tokens={usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}",
                file=sys.stderr,
                flush=True,
            )
            return event
        elif etype == "run_error":
            print(f"\n[error] {event.get('error')}", file=sys.stderr, flush=True)
            return event
        elif etype == "run_cancelled":
            print("\n[cancelled]", file=sys.stderr, flush=True)
            return event


async def _cmd_chat(args: argparse.Namespace) -> int:
    client, server = await _open_client(args)
    try:
        session = await client.create_session(title=args.title)
        session_id = session["id"]
        await client.attach(session_id)
        print(f"ClaudeDock 会话 {session_id} | 工作区: {session.get('workspace')}", file=sys.stderr)
        print("输入任务，/exit 退出，/cancel 取消当前任务。", file=sys.stderr)
        while True:
            try:
                prompt = await asyncio.to_thread(input, "\nclausedock> ")
            except EOFError:
                break
            prompt = prompt.strip()
            if not prompt:
                continue
            if prompt in ("/exit", "/quit", "exit", "quit"):
                break
            if prompt == "/cancel":
                try:
                    await client.cancel(session_id)
                except Exception as exc:
                    print(f"[cancel] {exc}", file=sys.stderr)
                continue
            try:
                await _run_turn(client, session_id, prompt, interactive=True)
            except Exception as exc:
                print(f"[error] {exc}", file=sys.stderr)
        return 0
    finally:
        await client.close()
        if server is not None:
            await server.close()


async def _cmd_run(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt)
    client, server = await _open_client(args)
    try:
        session = await client.create_session(title="run")
        session_id = session["id"]
        await client.attach(session_id)
        event = await _run_turn(client, session_id, prompt, interactive=False)
        return 0 if event.get("type") == "run_finished" and event.get("status") == "completed" else 1
    finally:
        await client.close()
        if server is not None:
            await server.close()


async def _cmd_daemon(args: argparse.Namespace) -> int:
    server = DaemonServer(
        workspace=args.workspace,
        host=args.host,
        port=args.port,
        provider_factory=_provider_factory(args.provider, args.model),
        config_factory=_config_factory(args.permission_mode),
        permission_mode=args.permission_mode,
        trace_dir=args.trace_dir,
        approval_timeout=args.approval_timeout,
    )
    await server.start()
    print(
        f"ClaudeDock daemon listening on {args.host}:{server.port} "
        f"(workspace={server.workspace})",
        flush=True,
    )
    try:
        await server.serve_forever()
    except asyncio.CancelledError:
        pass
    finally:
        await server.close()
    return 0


async def _cmd_sessions(args: argparse.Namespace) -> int:
    host, port = _parse_hostport(args.connect)
    client = DaemonClient(host, port)
    await client.connect()
    try:
        sessions = await client.list_sessions()
        if not sessions:
            print("No sessions.")
            return 0
        for s in sessions:
            print(
                f"{s['id']}  {s['title']}  messages={s['message_count']}  "
                f"active_run={s['active_run_id']}  workspace={s['workspace']}"
            )
        return 0
    finally:
        await client.close()


def _cmd_tui(args: argparse.Namespace) -> int:
    try:
        from .tui import run_tui
    except ImportError as exc:  # pragma: no cover
        print(f"TUI unavailable ({exc}). Install the extra: pip install 'clausedock[tui]'")
        return 1
    return run_tui(args)


async def _cmd_eval(args: argparse.Namespace) -> int:
    from ..eval.cli import run_eval_cli

    return await run_eval_cli(args)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", default=os.getcwd(), help="Workspace directory")
    parser.add_argument(
        "--provider",
        choices=["anthropic", "fake"],
        default="anthropic",
        help="LLM provider (fake = offline scripted demo)",
    )
    parser.add_argument("--model", default=None, help="Claude model id override")
    parser.add_argument(
        "--permission-mode",
        choices=["default", "acceptEdits", "plan", "bypassPermissions"],
        default="default",
    )
    parser.add_argument("--trace-dir", default=None, help="Directory for JSONL traces")
    parser.add_argument("--approval-timeout", type=float, default=300.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clausedock", description="ClaudeDock local AI coding agent"
    )
    parser.add_argument("--version", action="version", version=f"clausedock {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_daemon = sub.add_parser("daemon", help="Start the JSON-RPC daemon")
    _add_common(p_daemon)
    p_daemon.add_argument("--host", default="127.0.0.1")
    p_daemon.add_argument("--port", type=int, default=8765)
    p_daemon.set_defaults(func=lambda args: _cmd_daemon(args))

    p_chat = sub.add_parser("chat", help="Interactive streaming chat (embedded daemon by default)")
    _add_common(p_chat)
    p_chat.add_argument("--connect", default=None, help="Connect to host:port instead of embedding")
    p_chat.add_argument("--title", default="chat")
    p_chat.set_defaults(func=lambda args: _cmd_chat(args))

    p_run = sub.add_parser("run", help="Run a single prompt and exit")
    _add_common(p_run)
    p_run.add_argument("--connect", default=None, help="Connect to host:port instead of embedding")
    p_run.add_argument("prompt", nargs="+")
    p_run.set_defaults(func=lambda args: _cmd_run(args))

    p_sessions = sub.add_parser("sessions", help="List daemon sessions")
    p_sessions.add_argument("--connect", default="127.0.0.1:8765")
    p_sessions.set_defaults(func=lambda args: _cmd_sessions(args))

    p_tui = sub.add_parser("tui", help="Textual terminal UI")
    _add_common(p_tui)
    p_tui.add_argument("--connect", default=None)
    p_tui.add_argument("--title", default="tui")
    p_tui.set_defaults(func=lambda args: _cmd_tui_async(args))

    p_eval = sub.add_parser("eval", help="Run the 60-task benchmark / ablations")
    _add_common(p_eval)
    p_eval.add_argument("--dataset", default=None)
    p_eval.add_argument("--mode", choices=["benchmark", "ablation", "all"], default="benchmark")
    p_eval.add_argument("--output", default="eval_results")
    p_eval.add_argument("--limit", type=int, default=0, help="Run only the first N tasks")
    p_eval.add_argument(
        "--only",
        default=None,
        help="Comma-separated ablation config names (ablation mode), e.g. full,serial_tools",
    )
    p_eval.add_argument("--save-traces", action="store_true", help="Write per-task JSONL traces")
    p_eval.add_argument(
        "--keep-workspaces", action="store_true", help="Do not delete temporary task workspaces"
    )
    p_eval.set_defaults(func=lambda args: _cmd_eval(args))

    return parser


def _cmd_tui_async(args: argparse.Namespace) -> int:
    return _cmd_tui(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    try:
        result = func(args)
        if asyncio.iscoroutine(result):
            return asyncio.run(result)
        return int(result or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"clausedock: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
