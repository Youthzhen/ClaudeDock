"""Built-in file, search and shell tools."""

from __future__ import annotations

import asyncio
import fnmatch
import locale
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .base import (
    Tool,
    ToolContext,
    ToolExecutionError,
    ToolResult,
    ensure_inside_workspace,
)

_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
              ".pytest_cache", ".ruff_cache", ".clausedock"}


def _rel(ctx: ToolContext, path: Path) -> str:
    try:
        return path.resolve().relative_to(ctx.workspace.resolve()).as_posix()
    except Exception:
        return path.as_posix()


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


class ReadInput(BaseModel):
    path: str = Field(description="Relative path of the file to read")
    offset: int = Field(default=1, ge=1, description="1-based first line to return")
    limit: int = Field(default=2000, ge=1, le=5000, description="Maximum number of lines")


class ReadTool(Tool):
    name = "Read"
    description = "Read a UTF-8 text file in the workspace with line numbers."
    input_model = ReadInput
    read_only = True

    def access_paths(self, args: ReadInput) -> list[str]:
        return [args.path]

    def summarize(self, args: ReadInput) -> str:
        return f"Read({args.path})"

    async def run(self, args: ReadInput, ctx: ToolContext) -> ToolResult:
        path = ensure_inside_workspace(ctx.workspace, args.path)
        if not path.exists():
            raise ToolExecutionError(f"file not found: {args.path}")
        if path.is_dir():
            raise ToolExecutionError(f"path is a directory: {args.path}")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = args.offset - 1
        selected = lines[start : start + args.limit]
        if not selected:
            return ToolResult(content=f"({_rel(ctx, path)} has {len(lines)} lines, nothing at offset {args.offset})")
        out = "\n".join(f"{start + i + 1:>6}\t{line}" for i, line in enumerate(selected))
        if start + len(selected) < len(lines):
            out += f"\n... ({len(lines) - start - len(selected)} more lines)"
        if len(out) > 60_000:
            out = out[:60_000] + "\n... (output truncated)"
        return ToolResult(content=out, metadata={"path": _rel(ctx, path), "lines": len(lines)})


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


class WriteInput(BaseModel):
    path: str = Field(description="Relative path of the file to write")
    content: str = Field(description="Full file content")


class WriteTool(Tool):
    name = "Write"
    description = "Create or overwrite a file inside the workspace."
    input_model = WriteInput
    read_only = False
    requires_approval = True

    def access_paths(self, args: WriteInput) -> list[str]:
        return [args.path]

    def summarize(self, args: WriteInput) -> str:
        return f"Write({args.path}, {len(args.content)} chars)"

    async def run(self, args: WriteInput, ctx: ToolContext) -> ToolResult:
        path = ensure_inside_workspace(ctx.workspace, args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8", newline="\n")
        return ToolResult(
            content=f"Wrote {len(args.content)} chars to {_rel(ctx, path)}",
            metadata={"path": _rel(ctx, path)},
        )


# ---------------------------------------------------------------------------
# Edit
# ---------------------------------------------------------------------------


class EditInput(BaseModel):
    path: str = Field(description="Relative path of the file to edit")
    old_string: str = Field(description="Exact text to replace")
    new_string: str = Field(description="Replacement text")
    replace_all: bool = Field(default=False, description="Replace every occurrence")


class EditTool(Tool):
    name = "Edit"
    description = "Replace an exact string in a workspace file."
    input_model = EditInput
    read_only = False
    requires_approval = True

    def access_paths(self, args: EditInput) -> list[str]:
        return [args.path]

    def summarize(self, args: EditInput) -> str:
        return f"Edit({args.path}, {len(args.old_string)}->{len(args.new_string)} chars)"

    async def run(self, args: EditInput, ctx: ToolContext) -> ToolResult:
        path = ensure_inside_workspace(ctx.workspace, args.path)
        if not path.exists():
            raise ToolExecutionError(f"file not found: {args.path}")
        if args.old_string == "":
            raise ToolExecutionError("old_string must not be empty")
        if args.old_string == args.new_string:
            raise ToolExecutionError("old_string and new_string are identical")
        text = path.read_text(encoding="utf-8")
        count = text.count(args.old_string)
        if count == 0:
            raise ToolExecutionError(
                f"old_string not found in {_rel(ctx, path)}; read the file again before editing"
            )
        if count > 1 and not args.replace_all:
            raise ToolExecutionError(
                f"old_string appears {count} times in {_rel(ctx, path)}; "
                "provide more context or set replace_all=true"
            )
        if args.replace_all:
            new_text = text.replace(args.old_string, args.new_string)
        else:
            new_text = text.replace(args.old_string, args.new_string, 1)
        path.write_text(new_text, encoding="utf-8", newline="\n")
        return ToolResult(
            content=f"Edited {_rel(ctx, path)}: replaced {count if args.replace_all else 1} occurrence(s)",
            metadata={"path": _rel(ctx, path), "replacements": count if args.replace_all else 1},
        )


# ---------------------------------------------------------------------------
# Glob
# ---------------------------------------------------------------------------


class GlobInput(BaseModel):
    pattern: str = Field(description="Glob pattern, e.g. '**/*.py'")
    path: str = Field(default=".", description="Directory to search under")
    limit: int = Field(default=200, ge=1, le=2000)


class GlobTool(Tool):
    name = "Glob"
    description = "Find workspace files matching a glob pattern (sorted by path)."
    input_model = GlobInput
    read_only = True

    def access_paths(self, args: GlobInput) -> list[str]:
        return [args.path]

    def summarize(self, args: GlobInput) -> str:
        return f"Glob({args.pattern!r} in {args.path!r})"

    async def run(self, args: GlobInput, ctx: ToolContext) -> ToolResult:
        base = ensure_inside_workspace(ctx.workspace, args.path)
        if not base.exists():
            raise ToolExecutionError(f"directory not found: {args.path}")
        ws = ctx.workspace.resolve()
        results: list[str] = []
        try:
            matches = base.glob(args.pattern)
            for p in matches:
                try:
                    resolved = p.resolve()
                    rel = resolved.relative_to(ws).as_posix()
                except ValueError:
                    continue
                if p.is_file():
                    results.append(rel)
        except (ValueError, NotImplementedError) as exc:
            raise ToolExecutionError(f"invalid glob pattern: {exc}") from exc
        results = sorted(set(results))[: args.limit]
        return ToolResult(
            content="\n".join(results) if results else "No files found.",
            metadata={"count": len(results)},
        )


# ---------------------------------------------------------------------------
# Grep
# ---------------------------------------------------------------------------


class GrepInput(BaseModel):
    pattern: str = Field(description="Python regular expression")
    path: str = Field(default=".", description="Directory or file to search")
    glob: str = Field(default="*", description="Filename glob filter, e.g. '*.py'")
    ignore_case: bool = Field(default=False)
    max_results: int = Field(default=100, ge=1, le=1000)


class GrepTool(Tool):
    name = "Grep"
    description = "Search workspace text files with a regular expression."
    input_model = GrepInput
    read_only = True

    def access_paths(self, args: GrepInput) -> list[str]:
        return [args.path]

    def summarize(self, args: GrepInput) -> str:
        return f"Grep({args.pattern!r}, path={args.path!r}, glob={args.glob!r})"

    async def run(self, args: GrepInput, ctx: ToolContext) -> ToolResult:
        base = ensure_inside_workspace(ctx.workspace, args.path)
        if not base.exists():
            raise ToolExecutionError(f"path not found: {args.path}")
        try:
            regex = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
        except re.error as exc:
            raise ToolExecutionError(f"invalid regex: {exc}") from exc
        ws = ctx.workspace.resolve()
        files: list[Path] = []
        if base.is_file():
            files = [base]
        else:
            for root, dirs, names in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for name in sorted(names):
                    p = Path(root) / name
                    try:
                        rel = p.resolve().relative_to(ws).as_posix()
                    except ValueError:
                        continue
                    if fnmatch.fnmatch(name, args.glob) or fnmatch.fnmatch(rel, args.glob):
                        files.append(p)
        hits: list[str] = []
        for p in files:
            if len(hits) >= args.max_results:
                break
            try:
                if p.stat().st_size > 2_000_000:
                    continue
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = _rel(ctx, p)
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}:{line.strip()[:300]}")
                    if len(hits) >= args.max_results:
                        break
        return ToolResult(
            content="\n".join(hits) if hits else "No matches found.",
            metadata={"count": len(hits)},
        )


# ---------------------------------------------------------------------------
# Bash
# ---------------------------------------------------------------------------


class BashInput(BaseModel):
    command: str = Field(description="Shell command executed in the workspace")
    timeout: float = Field(default=120.0, ge=1.0, le=600.0)


class BashTool(Tool):
    name = "Bash"
    description = "Run a shell command inside the workspace and return its output."
    input_model = BashInput
    read_only = False
    exclusive = True
    requires_approval = True

    def summarize(self, args: BashInput) -> str:
        cmd = args.command if len(args.command) <= 120 else args.command[:117] + "..."
        return f"Bash({cmd})"

    async def run(self, args: BashInput, ctx: ToolContext) -> ToolResult:
        if not args.command.strip():
            raise ToolExecutionError("command must not be empty")
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        proc = await asyncio.create_subprocess_shell(
            args.command,
            cwd=str(ctx.workspace),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=args.timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return ToolResult(
                content=f"Command timed out after {args.timeout:.0f}s: {args.command}",
                is_error=True,
            )
        raw = stdout or b""
        output = _decode_output(raw)
        if len(output) > 30_000:
            output = output[:15_000] + "\n... (output truncated) ...\n" + output[-14_000:]
        code = proc.returncode or 0
        content = f"exit_code={code}\n{output}".rstrip()
        return ToolResult(
            content=content if content else f"exit_code={code}",
            is_error=code != 0,
            metadata={"exit_code": code},
        )


def _decode_output(raw: bytes) -> str:
    for enc in ("utf-8", locale.getpreferredencoding(False), "gbk"):
        try:
            return raw.decode(enc).strip()
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace").strip()


