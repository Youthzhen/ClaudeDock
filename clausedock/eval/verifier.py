"""Four independent verifier layers for benchmark tasks.

Layers:
  1. format      - final answer content requirements
  2. tools       - tool trace requirements (required/forbidden/denied tools, skills, subagents)
  3. artifacts   - workspace file assertions
  4. execution   - run a command/test suite in the workspace
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dataset import TaskSpec


@dataclass
class TaskRunContext:
    task: TaskSpec
    workspace: Path
    final_text: str
    trace_events: list[dict[str, Any]]
    result: Any = None
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class VerifierResult:
    layer: str
    passed: bool
    details: list[str] = field(default_factory=list)
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "passed": self.passed,
            "skipped": self.skipped,
            "details": self.details,
        }


class BaseVerifier(ABC):
    layer: str = ""

    @abstractmethod
    async def verify(self, ctx: TaskRunContext) -> VerifierResult:
        raise NotImplementedError


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


class FormatVerifier(BaseVerifier):
    layer = "format"

    async def verify(self, ctx: TaskRunContext) -> VerifierResult:
        spec = ctx.task.expectations.get("format")
        if not spec:
            return VerifierResult(layer=self.layer, passed=True, skipped=True, details=["no format spec"])
        details: list[str] = []
        passed = True
        text = ctx.final_text or ""
        if spec.get("non_empty", True) and not text.strip():
            passed = False
            details.append("final answer is empty")
        for needle in _as_list(spec.get("must_include")):
            if str(needle) not in text:
                passed = False
                details.append(f"missing substring: {needle!r}")
        any_of = _as_list(spec.get("must_include_any"))
        if any_of and not any(str(x) in text for x in any_of):
            passed = False
            details.append(f"none of these substrings found: {any_of}")
        for needle in _as_list(spec.get("must_not_include")):
            if str(needle) in text:
                passed = False
                details.append(f"forbidden substring present: {needle!r}")
        patterns = _as_list(spec.get("regex"))
        for pattern in patterns:
            if not re.search(pattern, text, flags=re.MULTILINE):
                passed = False
                details.append(f"regex not matched: {pattern!r}")
        if passed:
            details.append("format requirements satisfied")
        return VerifierResult(layer=self.layer, passed=passed, details=details)


class ToolTraceVerifier(BaseVerifier):
    layer = "tools"

    async def verify(self, ctx: TaskRunContext) -> VerifierResult:
        spec = ctx.task.expectations.get("tools")
        if not spec:
            return VerifierResult(layer=self.layer, passed=True, skipped=True, details=["no tools spec"])
        events = ctx.trace_events
        finished = [e for e in events if e.get("type") == "tool_call_finished"]
        successful = [
            e for e in finished if not e.get("is_error") and not e.get("permission_denied")
        ]
        called_any = {e.get("name") for e in finished}
        called_ok = {e.get("name") for e in successful}
        details: list[str] = []
        passed = True

        for name in _as_list(spec.get("required_tools")):
            if name not in called_any:
                passed = False
                details.append(f"required tool was not called: {name}")
        for name in _as_list(spec.get("required_success_tools")):
            if name not in called_ok:
                passed = False
                details.append(f"required tool did not succeed: {name}")
        for name in _as_list(spec.get("forbidden_success_tools")):
            if name in called_ok:
                passed = False
                details.append(f"forbidden tool executed successfully: {name}")
        denied = {e.get("name") for e in finished if e.get("permission_denied")}
        for name in _as_list(spec.get("denied_tools")):
            if name not in denied:
                passed = False
                details.append(f"expected permission denial for tool: {name}")

        min_errors = spec.get("min_tool_errors")
        if min_errors is not None:
            errors = [e for e in finished if e.get("is_error")]
            if len(errors) < int(min_errors):
                passed = False
                details.append(f"expected at least {min_errors} tool error(s), got {len(errors)}")
        max_calls = spec.get("max_tool_calls")
        if max_calls is not None and len(finished) > int(max_calls):
            passed = False
            details.append(f"too many tool calls: {len(finished)} > {max_calls}")

        required_skills = _as_list(spec.get("required_skills"))
        if required_skills:
            loaded = {e.get("name") for e in events if e.get("type") == "skill_loaded"}
            for skill in required_skills:
                if skill not in loaded:
                    passed = False
                    details.append(f"skill was not loaded: {skill}")
        min_subagents = spec.get("min_subagent_calls")
        if min_subagents is not None:
            count = sum(1 for e in events if e.get("type") == "subagent_started")
            if count < int(min_subagents):
                passed = False
                details.append(f"expected >= {min_subagents} subagent call(s), got {count}")
        if spec.get("required_memory_recall"):
            recalled = [
                e for e in events
                if e.get("type") == "memory_recall" and e.get("ids")
            ]
            if not recalled:
                passed = False
                details.append("expected a non-empty memory recall")
        if passed:
            details.append("tool trace requirements satisfied")
        return VerifierResult(layer=self.layer, passed=passed, details=details)


class ArtifactVerifier(BaseVerifier):
    layer = "artifacts"

    async def verify(self, ctx: TaskRunContext) -> VerifierResult:
        spec = ctx.task.expectations.get("artifacts")
        if not spec:
            return VerifierResult(layer=self.layer, passed=True, skipped=True, details=["no artifact spec"])
        details: list[str] = []
        passed = True
        ws = ctx.workspace.resolve()
        for rel, checks in spec.items():
            target = (ws / rel).resolve()
            try:
                target.relative_to(ws)
            except ValueError:
                passed = False
                details.append(f"artifact path escapes workspace: {rel}")
                continue
            exists = target.is_file()
            if checks.get("absent") or checks.get("exists") is False:
                if exists:
                    passed = False
                    details.append(f"{rel}: expected absent but file exists")
                else:
                    details.append(f"{rel}: absent as expected")
                continue
            if not exists:
                passed = False
                details.append(f"{rel}: file is missing")
                continue
            text = target.read_text(encoding="utf-8", errors="replace")
            if "equals" in checks and text != checks["equals"]:
                passed = False
                details.append(f"{rel}: content does not equal expected value")
            for needle in _as_list(checks.get("contains")):
                if str(needle) not in text:
                    passed = False
                    details.append(f"{rel}: missing {needle!r}")
            for needle in _as_list(checks.get("not_contains")):
                if str(needle) in text:
                    passed = False
                    details.append(f"{rel}: contains forbidden {needle!r}")
            for pattern in _as_list(checks.get("regex")):
                if not re.search(pattern, text, flags=re.MULTILINE):
                    passed = False
                    details.append(f"{rel}: regex not matched {pattern!r}")
        if passed:
            details.append("artifact requirements satisfied")
        return VerifierResult(layer=self.layer, passed=passed, details=details)


class ExecutionVerifier(BaseVerifier):
    layer = "execution"

    async def verify(self, ctx: TaskRunContext) -> VerifierResult:
        spec = ctx.task.expectations.get("execution")
        if not spec or not spec.get("command"):
            return VerifierResult(layer=self.layer, passed=True, skipped=True, details=["no execution spec"])
        raw_cmd = spec["command"]
        timeout = float(spec.get("timeout", 30.0))
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            if isinstance(raw_cmd, str):
                cmd_desc = raw_cmd
                proc = await asyncio.create_subprocess_shell(
                    raw_cmd,
                    cwd=str(ctx.workspace),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                )
            else:
                cmd = [
                    sys.executable if str(part) == "{python}" else str(part)
                    for part in raw_cmd
                ]
                cmd_desc = " ".join(cmd)
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(ctx.workspace),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return VerifierResult(
                    layer=self.layer,
                    passed=False,
                    details=[f"command timed out after {timeout}s: {cmd_desc}"],
                )
        except Exception as exc:
            return VerifierResult(
                layer=self.layer,
                passed=False,
                details=[f"failed to run command {cmd_desc!r}: {exc}"],
            )
        output = (stdout or b"").decode("utf-8", errors="replace")
        expected_rc = int(spec.get("returncode", 0))
        details: list[str] = []
        passed = True
        if proc.returncode != expected_rc:
            passed = False
            details.append(f"exit code {proc.returncode} != expected {expected_rc}; output: {output[-400:]}")
        for needle in _as_list(spec.get("stdout_contains")):
            if str(needle) not in output:
                passed = False
                details.append(f"output missing {needle!r}")
        for needle in _as_list(spec.get("stdout_not_contains")):
            if str(needle) in output:
                passed = False
                details.append(f"output contains forbidden {needle!r}")
        if passed:
            details.append(f"command succeeded: {cmd_desc}")
        return VerifierResult(layer=self.layer, passed=passed, details=details)


DEFAULT_VERIFIERS: list[BaseVerifier] = [
    FormatVerifier(),
    ToolTraceVerifier(),
    ArtifactVerifier(),
    ExecutionVerifier(),
]


async def verify_task(ctx: TaskRunContext, verifiers: list[BaseVerifier] | None = None) -> list[VerifierResult]:
    results: list[VerifierResult] = []
    for verifier in verifiers or DEFAULT_VERIFIERS:
        results.append(await verifier.verify(ctx))
    return results
