"""Textual TUI client for ClaudeDock (optional dependency: textual)."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any


def run_tui(args: argparse.Namespace) -> int:
    from textual.app import App, ComposeResult
    from textual.containers import Horizontal
    from textual.widgets import Button, Footer, Header, Input, RichLog, Static

    from .main import _open_client

    class ClaudeDockTUI(App):
        CSS = """
        Screen { layout: vertical; }
        #log { height: 1fr; border: round $accent; }
        #answer { height: auto; max-height: 12; padding: 0 1; color: $text; }
        #approval { height: auto; display: none; padding: 0 1; }
        #prompt { dock: bottom; }
        """
        BINDINGS = [("ctrl+c", "quit", "Quit")]

        def __init__(self, cli_args: argparse.Namespace):
            super().__init__()
            self.cli_args = cli_args
            self.client = None
            self.server = None
            self.session_id: str | None = None
            self.active_run_id: str | None = None
            self.pending_request_id: str | None = None
            self.buffer: list[str] = []
            self.connected = False

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            yield RichLog(id="log", wrap=True, markup=False)
            yield Static("", id="answer")
            with Horizontal(id="approval"):
                yield Button("批准 Approve", id="approve", variant="success")
                yield Button("拒绝 Deny", id="deny", variant="error")
            yield Input(placeholder="输入任务，回车发送...", id="prompt")
            yield Footer()

        def _log(self, text: str) -> None:
            self.query_one("#log", RichLog).write(text)

        async def on_mount(self) -> None:
            self.title = "ClaudeDock"
            self._log("正在连接 ClaudeDock...")
            try:
                self.client, self.server = await _open_client(self.cli_args)
                session = await self.client.create_session(title=self.cli_args.title)
                self.session_id = session["id"]
                await self.client.attach(self.session_id)
                self.connected = True
                self._log(f"会话 {self.session_id} 已就绪 | 工作区 {session.get('workspace')}")
                self._log("输入任务后回车；涉及写入/命令的权限请求会在下方出现批准按钮。")
                asyncio.create_task(self._consume())
            except Exception as exc:
                self._log(f"连接失败: {exc}")

        async def _consume(self) -> None:
            assert self.client is not None
            try:
                while True:
                    payload = await self.client.wait_for_event(self.session_id, timeout=None)
                    if payload.get("run_id") != self.active_run_id:
                        # permission requests use the run_id of the active run as well
                        if (payload.get("envelope") or {}).get("event", {}).get("type") != "permission_request":
                            continue
                    event = payload["event"]
                    etype = event.get("type")
                    agent_id = event.get("agent_id", "main")
                    if etype == "text_delta":
                        if agent_id == "main":
                            self.buffer.append(str(event.get("text", "")))
                            self.query_one("#answer", Static).update("".join(self.buffer))
                    elif etype == "tool_started" and agent_id == "main":
                        self._log(f"[tool] {event.get('name')} {'(early)' if event.get('early') else ''}")
                    elif etype == "tool_finished" and agent_id == "main":
                        flag = "ERROR" if event.get("is_error") else "ok"
                        self._log(f"[tool] {event.get('name')} {flag}")
                    elif etype == "compaction":
                        self._log(
                            f"[context] {event.get('kind')}: "
                            f"{event.get('before_tokens')} -> {event.get('after_tokens')} tokens"
                        )
                    elif etype == "subagent_started":
                        self._log(f"[subagent] {event.get('description', '')}")
                    elif etype == "permission_request":
                        self.pending_request_id = str(event.get("request_id"))
                        self._log(f"[permission] {event.get('summary', event.get('tool'))}")
                        self.query_one("#approval").styles.display = "block"
                    elif etype == "run_finished":
                        text = "".join(self.buffer).strip()
                        if text:
                            self._log(f"assistant: {text}")
                        self.buffer.clear()
                        self.query_one("#answer", Static).update("")
                        self._log(
                            f"[done] status={event.get('status')} turns={event.get('turns')} "
                            f"elapsed={event.get('elapsed_ms')}ms"
                        )
                        self._finish_run()
                    elif etype == "run_error":
                        self._log(f"[error] {event.get('error')}")
                        self._finish_run()
                    elif etype == "run_cancelled":
                        self._log("[cancelled]")
                        self._finish_run()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self._log(f"[connection] {exc}")

        def _finish_run(self) -> None:
            self.active_run_id = None
            self.pending_request_id = None
            self.query_one("#approval").styles.display = "none"
            self.query_one("#prompt", Input).disabled = False
            self.query_one("#prompt", Input).focus()

        async def on_input_submitted(self, event: Input.Submitted) -> None:
            text = event.value.strip()
            event.input.value = ""
            if not text or not self.connected or self.client is None:
                return
            if self.active_run_id is not None:
                self._log("上一个任务仍在运行，请稍候或使用 ctrl+c 退出。")
                return
            try:
                response = await self.client.prompt(self.session_id, text)
                self.active_run_id = response["run_id"]
                self.buffer.clear()
                self.query_one("#prompt", Input).disabled = True
                self._log(f"user: {text}")
            except Exception as exc:
                self._log(f"[error] {exc}")

        async def on_button_pressed(self, event: Button.Pressed) -> None:
            if self.pending_request_id is None or self.client is None:
                return
            approved = event.button.id == "approve"
            request_id = self.pending_request_id
            self.pending_request_id = None
            self.query_one("#approval").styles.display = "none"
            try:
                await self.client.approve(self.session_id, request_id, approved)
            except Exception as exc:
                self._log(f"[permission] {exc}")

        async def on_unmount(self) -> None:
            if self.client is not None:
                try:
                    await self.client.close()
                except Exception:
                    pass
            if self.server is not None:
                try:
                    await self.server.close()
                except Exception:
                    pass

    ClaudeDockTUI(args).run()
    return 0
