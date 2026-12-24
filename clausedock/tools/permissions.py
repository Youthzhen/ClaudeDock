"""Permission rules and human-in-the-loop approval."""

from __future__ import annotations

import asyncio
import fnmatch
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel

from ..models import PermissionDecision, PermissionRequest
from .base import Tool, ToolContext

ApprovalHandler = Callable[[PermissionRequest], Awaitable[bool]]


@dataclass
class PermissionRule:
    tool: str = "*"
    action: Literal["allow", "deny", "ask"] = "ask"
    path_pattern: str | None = None
    command_pattern: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PermissionRule":
        return cls(
            tool=raw.get("tool", "*"),
            action=raw.get("action", "ask"),
            path_pattern=raw.get("path"),
            command_pattern=raw.get("command"),
        )


class PermissionManager:
    """Evaluates rules, asks the user when needed and records an audit trail."""

    def __init__(
        self,
        *,
        workspace: Path,
        mode: str = "default",
        rules: list[PermissionRule] | None = None,
        approval_handler: ApprovalHandler | None = None,
        approval_timeout: float = 300.0,
        session_id: str = "default",
    ):
        self.workspace = workspace.resolve()
        self.mode = mode
        self.rules = list(rules or [])
        self.approval_handler = approval_handler
        self.approval_timeout = approval_timeout
        self.session_id = session_id
        self.audit: list[dict[str, Any]] = []

    # -- rule matching -----------------------------------------------------
    def _rule_matches(self, rule: PermissionRule, tool: Tool, args: BaseModel) -> bool:
        if not fnmatch.fnmatch(tool.name, rule.tool):
            return False
        if rule.command_pattern:
            command = getattr(args, "command", None)
            if not isinstance(command, str):
                return False
            if not re.search(rule.command_pattern, command):
                return False
        if rule.path_pattern:
            try:
                raw_paths = list(tool.access_paths(args))
            except Exception:
                raw_paths = []
            raw_field = getattr(args, "path", None)
            if isinstance(raw_field, str):
                raw_paths.append(raw_field)
            candidates: list[str] = []
            for raw in raw_paths:
                p = Path(raw)
                if p.is_absolute():
                    try:
                        candidates.append(p.resolve().relative_to(self.workspace).as_posix())
                    except ValueError:
                        candidates.append(p.as_posix())
                else:
                    candidates.append(Path(raw).as_posix())
            if not candidates:
                return False
            if not any(
                fnmatch.fnmatch(c, rule.path_pattern)
                or fnmatch.fnmatch(Path(c).name, rule.path_pattern)
                for c in candidates
            ):
                return False
        return True

    def _classify(self, tool: Tool, args: BaseModel) -> tuple[str, str]:
        for action in ("deny", "allow", "ask"):
            for rule in self.rules:
                if rule.action == action and self._rule_matches(rule, tool, args):
                    return action, f"rule:{rule.action}:{rule.tool}"
        if self.mode == "bypassPermissions":
            return "allow", "mode:bypassPermissions"
        if tool.read_only or not tool.requires_approval:
            return "allow", "read_only" if tool.read_only else "no_approval_required"
        if self.mode == "plan":
            return "deny", "mode:plan"
        if self.mode == "acceptEdits" and tool.name in ("Write", "Edit"):
            return "allow", "mode:acceptEdits"
        return "ask", f"mode:{self.mode}"

    # -- public API --------------------------------------------------------
    async def check(self, tool: Tool, args: BaseModel, ctx: ToolContext) -> PermissionDecision:
        action, reason = self._classify(tool, args)
        request_id = uuid.uuid4().hex[:12]
        request = PermissionRequest(
            id=request_id,
            session_id=self.session_id,
            tool=tool.name,
            arguments=_safe_args(args),
            summary=tool.summarize(args),
            read_only=tool.read_only,
        )
        if ctx.trace is not None:
            ctx.trace.record(
                "permission_request",
                agent_id=ctx.agent_id,
                request_id=request_id,
                tool=tool.name,
                summary=request.summary,
                policy=action,
                reason=reason,
            )

        approved = action == "allow"
        final_reason = reason
        if action == "ask":
            if self.approval_handler is None:
                approved = False
                final_reason = "no approval handler; denied"
            else:
                try:
                    approved = await asyncio.wait_for(
                        self.approval_handler(request), timeout=self.approval_timeout
                    )
                    final_reason = (
                        "approved_by_user" if approved else "denied_by_user"
                    )
                except asyncio.TimeoutError:
                    approved = False
                    final_reason = "approval_timeout"
                except Exception as exc:  # handler failures must deny, not crash the run
                    approved = False
                    final_reason = f"approval_handler_error: {exc}"

        decision = PermissionDecision(
            request_id=request_id,
            approved=approved,
            reason=final_reason,
            mode=self.mode,
        )
        self.audit.append(
            {
                "request_id": request_id,
                "tool": tool.name,
                "arguments": request.arguments,
                "approved": approved,
                "reason": final_reason,
                "mode": self.mode,
            }
        )
        if ctx.trace is not None:
            ctx.trace.record(
                "permission_decision",
                agent_id=ctx.agent_id,
                request_id=request_id,
                tool=tool.name,
                approved=approved,
                reason=final_reason,
                mode=self.mode,
            )
        return decision


def _safe_args(args: BaseModel) -> dict[str, Any]:
    raw = args.model_dump(exclude_none=True)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, str) and len(v) > 2_000:
            out[k] = v[:2_000] + f"...<truncated {len(v)} chars>"
        else:
            out[k] = v
    return out
