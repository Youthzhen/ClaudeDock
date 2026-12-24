from __future__ import annotations

import json

from clausedock.agent import Agent
from clausedock.config import AgentConfig
from clausedock.llm import ScriptedLLM, ScriptedToolCall, ScriptedTurn
from clausedock.tools import MemoryStore, PermissionManager, SkillManager


def _perms(workspace, approve=True, mode="default"):
    async def handler(_request):
        return approve

    return PermissionManager(
        workspace=workspace, mode=mode, approval_handler=handler, session_id="test"
    )


async def test_react_loop_with_read_and_write(workspace):
    (workspace / "a.txt").write_text("hello", encoding="utf-8")
    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ScriptedToolCall("Read", {"path": "a.txt"}),
                    ScriptedToolCall("Write", {"path": "out/b.txt", "content": "world"}),
                ]
            ),
            ScriptedTurn(text="完成：读取 a.txt 并写入 out/b.txt"),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(permission_mode="default"),
        permissions=_perms(workspace, approve=True),
    )
    result = await agent.run("读取并写入文件")
    assert result.status == "completed" and result.turns == 2
    assert "out/b.txt" in result.text
    assert (workspace / "out" / "b.txt").read_text(encoding="utf-8") == "world"

    # second API call sees both tool results in a single user message
    second = provider.requests[1]
    last = second["messages"][-1]
    assert last.role == "user"
    results = last.tool_results()
    assert any("hello" in b.content for b in results)
    assert any("Wrote 5 chars to out/b.txt" in b.content for b in results)
    assert all(not b.is_error for b in results)

    summary = result.trace_summary
    assert summary["tool_calls"] == 2 and summary["tool_errors"] == 0
    assert summary["llm_calls"] == 2
    assert summary["task_input_tokens"] > 0 and summary["agent_output_tokens"] > 0
    assert result.usage.prompt_tokens > 0 and result.usage.output_tokens > 0
    assert {e["type"] for e in agent.tracer.events} >= {
        "run_started",
        "turn_started",
        "memory_recall",
        "tool_call_started",
        "tool_call_finished",
        "llm_usage",
        "run_finished",
    }


async def test_permission_denial_is_reported_to_model(workspace):
    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(tool_calls=[ScriptedToolCall("Write", {"path": "blocked.txt", "content": "x"})]),
            ScriptedTurn(text="写入被拒绝，我不会绕过权限"),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(permission_mode="default"),
        permissions=_perms(workspace, approve=False),
    )
    result = await agent.run("写文件")
    assert not (workspace / "blocked.txt").exists()
    assert result.status == "completed"
    tool_result = provider.requests[1]["messages"][-1].tool_results()[0]
    assert tool_result.is_error and "Permission denied" in tool_result.content
    assert result.trace_summary["permission_denials"] == 1
    assert any(e["type"] == "permission_request" for e in agent.tracer.events)


async def test_validation_error_is_fed_back(workspace):
    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(tool_calls=[ScriptedToolCall("NoSuchTool", {})]),
            ScriptedTurn(tool_calls=[ScriptedToolCall("Read", {"offset": "not-int"})]),
            ScriptedTurn(text="工具不可用或参数错误，已停止"),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(permission_mode="default"),
        permissions=_perms(workspace),
    )
    result = await agent.run("试错")
    assert result.status == "completed"
    assert result.trace_summary["tool_errors"] == 2
    final_tool_result = provider.requests[-1]["messages"][-1].tool_results()[0]
    assert "Invalid arguments" in final_tool_result.content


async def test_skills_are_progressively_disclosed(workspace):
    skills_dir = workspace / ".clausedock" / "skills" / "tiny-skill"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        "---\nname: tiny-skill\ndescription: A tiny test skill description\n---\n\n"
        "BODY_SECRET_INSTRUCTION\n",
        encoding="utf-8",
    )
    manager = SkillManager([workspace / ".clausedock" / "skills"])
    assert manager.names() == ["tiny-skill"]

    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(tool_calls=[ScriptedToolCall("Skill", {"name": "tiny-skill"})]),
            ScriptedTurn(text="已按技能说明完成"),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(enable_skills=True, permission_mode="bypassPermissions"),
        permissions=_perms(workspace),
        skills=manager,
    )
    result = await agent.run("使用 tiny-skill")
    assert result.status == "completed"
    first_system = provider.requests[0]["system"]
    assert "tiny-skill: A tiny test skill description" in first_system
    assert "BODY_SECRET_INSTRUCTION" not in first_system
    tool_result = provider.requests[1]["messages"][-1].tool_results()[0]
    assert "BODY_SECRET_INSTRUCTION" in tool_result.content
    assert any(e["type"] == "skill_loaded" and e["name"] == "tiny-skill" for e in agent.tracer.events)
    assert "tiny-skill" in manager.loaded


async def test_memory_recall_and_memory_tools(workspace):
    store = MemoryStore(workspace / ".clausedock" / "memory.jsonl")
    entry = store.add("用户偏好使用 pytest 而不是 unittest", tags=["preference"])

    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(tool_calls=[ScriptedToolCall("MemorySearch", {"query": "测试框架 偏好"})]),
            ScriptedTurn(tool_calls=[ScriptedToolCall("MemorySave", {"content": "项目使用 Python 3.10", "tags": ["env"]})]),
            ScriptedTurn(text="你偏好 pytest；已记住 Python 3.10"),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(enable_memory=True, permission_mode="bypassPermissions"),
        permissions=_perms(workspace),
        memory=store,
    )
    result = await agent.run("我偏好用什么测试框架？")
    assert result.status == "completed"
    first_system = provider.requests[0]["system"]
    assert "<recalled_memories>" in first_system and "pytest" in first_system
    assert any(e["type"] == "memory_recall" and entry.id in e["ids"] for e in agent.tracer.events)

    search_result = provider.requests[1]["messages"][-1].tool_results()[0]
    assert "pytest" in search_result.content and not search_result.is_error
    assert any(e["type"] == "memory_saved" for e in agent.tracer.events)

    # persisted and reloadable
    reloaded = MemoryStore(workspace / ".clausedock" / "memory.jsonl")
    assert any("Python 3.10" in e.content for e in reloaded.all())


async def test_subagent_delegation_uses_separate_context_and_forwards_trace(workspace):
    (workspace / "data.txt").write_text("42", encoding="utf-8")
    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ScriptedToolCall(
                        "Task",
                        {"description": "读取数据文件", "prompt": "读取 data.txt 并只返回其中的数字"},
                    )
                ]
            ),
            ScriptedTurn(text="主代理：子任务结果是 42"),
        ],
        subagent_turns=[
            ScriptedTurn(tool_calls=[ScriptedToolCall("Read", {"path": "data.txt"})]),
            ScriptedTurn(text="子代理结论: 42"),
        ],
    )
    events = []
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(permission_mode="bypassPermissions"),
        permissions=_perms(workspace),
    )
    agent.add_event_listener(events.append)
    result = await agent.run("委派读取任务")
    assert result.status == "completed"
    assert "42" in result.text
    task_result = provider.requests[1]["messages"][-1].tool_results()[0]
    assert "子代理结论: 42" in task_result.content and not task_result.is_error

    types = [e["type"] for e in agent.tracer.events]
    assert "subagent_started" in types and "subagent_finished" in types
    child_events = [e for e in agent.tracer.events if e["agent_id"].startswith("main:sub")]
    assert any(e["type"] == "tool_call_finished" and e["name"] == "Read" for e in child_events)
    assert any(e["type"] == "llm_usage" and e["agent_id"].startswith("main:sub") for e in child_events)
    sub_events = [e for e in events if e.get("subagent_id") or str(e.get("agent_id", "")).startswith("main:sub")]
    assert any(e["type"] == "subagent_started" for e in sub_events)
    assert result.trace_summary["subagent_calls"] == 1


async def test_feature_toggles_filter_tools(workspace):
    provider = ScriptedLLM(turns=[])
    config = AgentConfig(
        enable_skills=False,
        enable_memory=False,
        enable_subagents=False,
        enable_task_state=False,
        enable_mcp=False,
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=config,
        permissions=_perms(workspace),
    )
    names = set(agent.registry.names())
    assert {"Read", "Write", "Edit", "Glob", "Grep", "Bash"} <= names
    assert not ({"Skill", "MemorySearch", "MemorySave", "Task", "TaskCreate"} & names)
    assert agent.skills is None and agent.memory is None and agent.tasks is None

    restricted = Agent(
        provider=ScriptedLLM(turns=[ScriptedTurn(text="ok")]),
        workspace=workspace,
        config=AgentConfig(permission_mode="bypassPermissions"),
        permissions=_perms(workspace),
    )
    full_names = set(restricted.registry.names())
    assert {"Skill", "MemorySearch", "MemorySave", "Task", "TaskCreate", "TaskUpdate", "TaskList"} <= full_names


async def test_task_state_tools_and_persistence(workspace):
    provider = ScriptedLLM(
        turns=[
            ScriptedTurn(tool_calls=[ScriptedToolCall("TaskCreate", {"subject": "实现接口", "description": "新增 /orders"})]),
            ScriptedTurn(tool_calls=[ScriptedToolCall("TaskUpdate", {"task_id": "1", "status": "completed"})]),
            ScriptedTurn(text="任务已完成"),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=workspace,
        config=AgentConfig(permission_mode="bypassPermissions"),
        permissions=_perms(workspace),
        session_id="tasks-test",
    )
    result = await agent.run("建任务并完成")
    assert result.status == "completed"
    assert result.tasks and result.tasks[0]["status"] == "completed"
    assert any(e["type"] == "task_created" for e in agent.tracer.events)
    assert any(e["type"] == "task_updated" for e in agent.tracer.events)
    path = workspace / ".clausedock" / "tasks" / "tasks-test.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["tasks"][0]["subject"] == "实现接口"
