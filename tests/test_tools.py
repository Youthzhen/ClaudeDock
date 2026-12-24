from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from clausedock.tools import (
    BashInput,
    BashTool,
    EditInput,
    EditTool,
    GlobInput,
    GlobTool,
    GrepInput,
    GrepTool,
    PermissionManager,
    PermissionRule,
    ReadInput,
    ReadTool,
    ToolContext,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    WriteInput,
    WriteTool,
)


class WriteReviewInput(BaseModel):
    path: str
    content: str


async def test_read_write_edit_roundtrip(workspace):
    ctx = ToolContext(workspace=workspace)
    write, read, edit = WriteTool(), ReadTool(), EditTool()
    res = await write.run(WriteInput(path="pkg/app.py", content="VALUE = 1\nprint(VALUE)\n"), ctx)
    assert "Wrote" in res.content and (workspace / "pkg" / "app.py").is_file()

    res = await read.run(ReadInput(path="pkg/app.py"), ctx)
    assert "VALUE = 1" in res.content and "1\t" in res.content

    await edit.run(EditInput(path="pkg/app.py", old_string="VALUE = 1", new_string="VALUE = 2"), ctx)
    assert (workspace / "pkg" / "app.py").read_text(encoding="utf-8").startswith("VALUE = 2")

    with pytest.raises(ToolExecutionError, match="not found"):
        await edit.run(EditInput(path="pkg/app.py", old_string="missing", new_string="x"), ctx)


async def test_edit_requires_unique_match_unless_replace_all(workspace):
    ctx = ToolContext(workspace=workspace)
    (workspace / "f.txt").write_text("a a a", encoding="utf-8")
    tool = EditTool()
    with pytest.raises(ToolExecutionError, match="appears 3 times"):
        await tool.run(EditInput(path="f.txt", old_string="a", new_string="b"), ctx)
    res = await tool.run(
        EditInput(path="f.txt", old_string="a", new_string="b", replace_all=True), ctx
    )
    assert "3 occurrence" in res.content
    assert (workspace / "f.txt").read_text(encoding="utf-8") == "b b b"


async def test_write_and_read_reject_workspace_escape(workspace, tmp_path):
    ctx = ToolContext(workspace=workspace)
    with pytest.raises(ToolExecutionError, match="escapes"):
        await WriteTool().run(WriteInput(path="../outside.txt", content="x"), ctx)
    assert not (tmp_path / "outside.txt").exists()
    with pytest.raises(ToolExecutionError, match="escapes"):
        await ReadTool().run(ReadInput(path="../outside.txt"), ctx)


async def test_glob_and_grep(workspace):
    ctx = ToolContext(workspace=workspace)
    (workspace / "src").mkdir()
    (workspace / "src" / "a.py").write_text("def needle():\n    return 1\n", encoding="utf-8")
    (workspace / "src" / "b.txt").write_text("needle in text", encoding="utf-8")
    (workspace / ".hidden").mkdir()
    (workspace / ".hidden" / "secret.py").write_text("needle hidden", encoding="utf-8")

    res = await GlobTool().run(GlobInput(pattern="**/*.py"), ctx)
    assert "src/a.py" in res.content and ".hidden/secret.py" in res.content

    res = await GrepTool().run(GrepInput(pattern="needle", glob="*.py"), ctx)
    assert "src/a.py:1:def needle():" in res.content
    res = await GrepTool().run(GrepInput(pattern="NEEDLE", ignore_case=True, glob="*.txt"), ctx)
    assert "src/b.txt:1:needle in text" in res.content
    with pytest.raises(ToolExecutionError, match="invalid regex"):
        await GrepTool().run(GrepInput(pattern="("), ctx)


async def test_bash_tool_captures_output_and_exit_code(workspace):
    ctx = ToolContext(workspace=workspace)
    tool = BashTool()
    res = await tool.run(
        BashInput(command=f'"{sys.executable}" -c "print(6*7)"'), ctx
    )
    assert not res.is_error and "42" in res.content and "exit_code=0" in res.content

    res = await tool.run(
        BashInput(command=f'"{sys.executable}" -c "import sys; sys.exit(3)"'), ctx
    )
    assert res.is_error and res.metadata["exit_code"] == 3


async def test_registry_validation_and_duplicate(workspace):
    reg = ToolRegistry()
    reg.register(ReadTool())
    with pytest.raises(ValueError, match="already registered"):
        reg.register(ReadTool())
    with pytest.raises(ToolNotFoundError):
        reg.validate("Nope", {})
    with pytest.raises(ToolValidationError) as excinfo:
        reg.validate("Read", {"offset": "abc"})
    assert "offset" in str(excinfo.value)
    with pytest.raises(ToolValidationError):
        reg.validate("Read", ["not", "a", "dict"])  # type: ignore[arg-type]

    class BadName(ReadTool):
        name = "bad name!"

    with pytest.raises(ValueError, match="invalid tool name"):
        reg.register(BadName())


async def _decision(manager, tool, args, ctx):
    return await manager.check(tool, args, ctx)


async def test_permission_modes_and_rules(workspace):
    calls = []

    async def approve_all(request):
        calls.append(request.tool)
        return True

    read_tool, write_tool, bash_tool = ReadTool(), WriteTool(), BashTool()
    read_args = ReadInput(path="a.txt")
    write_args = WriteInput(path="a.txt", content="x")
    bash_args = BashInput(command="pytest -q")
    ctx = ToolContext(workspace=workspace)

    # default: reads allowed without asking, writes ask
    mgr = PermissionManager(workspace=workspace, mode="default", approval_handler=approve_all)
    d = await _decision(mgr, read_tool, read_args, ctx)
    assert d.approved and d.reason == "read_only"
    d = await _decision(mgr, write_tool, write_args, ctx)
    assert d.approved and d.reason == "approved_by_user" and calls == ["Write"]

    # deny by handler
    async def deny_all(_request):
        return False

    mgr = PermissionManager(workspace=workspace, mode="default", approval_handler=deny_all)
    d = await _decision(mgr, write_tool, write_args, ctx)
    assert not d.approved and d.reason == "denied_by_user"

    # no handler -> denied, never silently allowed
    mgr = PermissionManager(workspace=workspace, mode="default")
    d = await _decision(mgr, write_tool, write_args, ctx)
    assert not d.approved and "no approval handler" in d.reason

    # plan mode denies writes outright
    asked = []

    async def handler(request):
        asked.append(request.tool)
        return True

    mgr = PermissionManager(workspace=workspace, mode="plan", approval_handler=handler)
    d = await _decision(mgr, write_tool, write_args, ctx)
    assert not d.approved and d.reason == "mode:plan" and asked == []
    assert (await _decision(mgr, read_tool, read_args, ctx)).approved

    # acceptEdits auto-allows Write/Edit but still asks for Bash
    mgr = PermissionManager(workspace=workspace, mode="acceptEdits", approval_handler=handler)
    d = await _decision(mgr, write_tool, write_args, ctx)
    assert d.approved and d.reason == "mode:acceptEdits"
    d = await _decision(mgr, bash_tool, bash_args, ctx)
    assert d.approved and asked == ["Bash"]

    # rules: explicit deny wins over bypass mode and allow rules
    rules = [
        PermissionRule(tool="Bash", action="allow", command_pattern=r"^pytest\b"),
        PermissionRule(tool="Write", action="deny", path_pattern="secrets/*"),
        PermissionRule(tool="Bash", action="deny", command_pattern=r"rm\s+-rf"),
    ]
    mgr = PermissionManager(
        workspace=workspace, mode="bypassPermissions", rules=rules, approval_handler=handler
    )
    denied = WriteInput(path="secrets/token.txt", content="x")
    d = await _decision(mgr, write_tool, denied, ctx)
    assert not d.approved and d.reason.startswith("rule:deny")
    allowed = WriteInput(path="src/main.py", content="x")
    assert (await _decision(mgr, write_tool, allowed, ctx)).approved
    assert (await _decision(mgr, bash_tool, bash_args, ctx)).approved
    d = await _decision(mgr, bash_tool, BashInput(command="rm -rf /tmp/x"), ctx)
    assert not d.approved and d.reason.startswith("rule:deny")
    assert len(mgr.audit) == 4
