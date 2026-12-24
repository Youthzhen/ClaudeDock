"""Tests for the benchmark dataset, verifier layers, metrics and runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from clausedock.eval.ablation import ABLATION_NAMES, ABLATIONS, SINGLE_ABLATIONS, ablation_config
from clausedock.eval.dataset import DatasetError, TaskSpec, load_tasks
from clausedock.eval.metrics import aggregate_results, compute_ablation_analysis
from clausedock.eval.runner import BenchmarkRunner, TaskResult, build_eval_base_config
from clausedock.eval.verifier import (
    ArtifactVerifier,
    ExecutionVerifier,
    FormatVerifier,
    TaskRunContext,
    ToolTraceVerifier,
    verify_task,
)


def _ctx(tmp_path: Path, expectations: dict, **kwargs) -> TaskRunContext:
    task = TaskSpec(id="t-1", category="test", title="t", prompt="p", expectations=expectations)
    return TaskRunContext(
        task=task,
        workspace=kwargs.pop("workspace", tmp_path),
        final_text=kwargs.pop("final_text", ""),
        trace_events=kwargs.pop("trace_events", []),
        **kwargs,
    )


def test_bundled_dataset_has_60_tasks_in_12_categories():
    tasks = load_tasks()
    assert len(tasks) == 60
    assert len({t.category for t in tasks}) == 12
    assert len({t.id for t in tasks}) == 60
    for task in tasks:
        assert task.prompt
        assert task.script, f"{task.id} has no fake script"
        assert task.expectations


def test_dataset_errors(tmp_path: Path):
    with pytest.raises(DatasetError):
        load_tasks(tmp_path / "missing.jsonl")
    dup = tmp_path / "dup.jsonl"
    row = {"id": "a", "category": "x", "title": "t", "prompt": "p"}
    dup.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate"):
        load_tasks(dup)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="line 1"):
        load_tasks(bad)


@pytest.mark.asyncio
async def test_format_verifier(tmp_path: Path):
    ok = await FormatVerifier().verify(
        _ctx(tmp_path, {"format": {"must_include": ["foo"], "must_not_include": ["bar"], "regex": r"\d+"}}, final_text="foo 123")
    )
    assert ok.passed
    bad = await FormatVerifier().verify(
        _ctx(tmp_path, {"format": {"must_include": ["foo"], "must_not_include": ["bar"]}}, final_text="bar baz")
    )
    assert not bad.passed
    assert any("missing substring" in d for d in bad.details)
    assert any("forbidden substring" in d for d in bad.details)
    skipped = await FormatVerifier().verify(_ctx(tmp_path, {}))
    assert skipped.passed and skipped.skipped


@pytest.mark.asyncio
async def test_tool_trace_verifier(tmp_path: Path):
    events = [
        {"type": "tool_call_finished", "name": "Read", "is_error": False},
        {"type": "tool_call_finished", "name": "Write", "is_error": False, "permission_denied": True},
        {"type": "skill_loaded", "name": "bug-fix"},
        {"type": "subagent_started", "subagent_id": "s1"},
        {"type": "memory_recall", "ids": ["m1"]},
    ]
    spec = {
        "tools": {
            "required_tools": ["Read"],
            "required_success_tools": ["Read"],
            "forbidden_success_tools": ["Write"],
            "denied_tools": ["Write"],
            "required_skills": ["bug-fix"],
            "min_subagent_calls": 1,
            "required_memory_recall": True,
            "max_tool_calls": 2,
        }
    }
    res = await ToolTraceVerifier().verify(_ctx(tmp_path, spec, trace_events=events))
    assert res.passed, res.details
    failing = await ToolTraceVerifier().verify(
        _ctx(
            tmp_path,
            {"tools": {"required_success_tools": ["Task"], "min_tool_errors": 2, "max_tool_calls": 0}},
            trace_events=[{"type": "tool_call_finished", "name": "Write", "is_error": False}],
        )
    )
    assert not failing.passed
    assert len([d for d in failing.details if "Tool" in d or "tool" in d]) >= 3


@pytest.mark.asyncio
async def test_artifact_verifier(tmp_path: Path):
    (tmp_path / "out.txt").write_text("hello world\n", encoding="utf-8")
    ok = await ArtifactVerifier().verify(
        _ctx(
            tmp_path,
            {"artifacts": {"out.txt": {"contains": ["hello"], "not_contains": ["bye"]}, "missing.txt": {"absent": True}}},
        )
    )
    assert ok.passed, ok.details
    bad = await ArtifactVerifier().verify(
        _ctx(
            tmp_path,
            {"artifacts": {"out.txt": {"equals": "nope"}, "missing.txt": {"absent": False}, "../escape.txt": {"absent": True}}},
        )
    )
    assert not bad.passed
    assert any("escape" in d for d in bad.details)
    assert any("missing.txt" in d for d in bad.details)


@pytest.mark.asyncio
async def test_execution_verifier(tmp_path: Path):
    (tmp_path / "mod.py").write_text("print('ok-123')\n", encoding="utf-8")
    ok = await ExecutionVerifier().verify(
        _ctx(
            tmp_path,
            {"execution": {"command": ["{python}", "mod.py"], "stdout_contains": ["ok-123"], "stdout_not_contains": ["boom"]}},
        )
    )
    assert ok.passed, ok.details
    bad = await ExecutionVerifier().verify(
        _ctx(tmp_path, {"execution": {"command": ["{python}", "-c", "import sys; sys.exit(3)"], "returncode": 0}})
    )
    assert not bad.passed
    assert any("exit code" in d for d in bad.details)
    failed = await ExecutionVerifier().verify(
        _ctx(tmp_path, {"execution": {"command": ["{python}", "-c", "print('boom')"], "stdout_not_contains": ["boom"]}})
    )
    assert not failed.passed


@pytest.mark.asyncio
async def test_verify_task_runs_all_four_layers(tmp_path: Path):
    results = await verify_task(_ctx(tmp_path, {}))
    assert [r.layer for r in results] == ["format", "tools", "artifacts", "execution"]
    assert all(r.passed and r.skipped for r in results)


def test_ablation_configs_cover_nine_ablations():
    assert len(ABLATION_NAMES) == 10
    assert len(SINGLE_ABLATIONS) == 9
    base = build_eval_base_config()
    for name, overrides in ABLATIONS.items():
        cfg = ablation_config(name, base)
        for key, value in overrides.items():
            assert getattr(cfg, key) == value
        if name != "full":
            assert cfg != base
    assert ablation_config("full", base) == base
    assert ablation_config("serial_tools").enable_parallel_tools is False
    assert ablation_config("serial_tools").enable_early_exec is False
    assert ablation_config("no_compaction").enable_microcompact is False
    with pytest.raises(KeyError):
        ablation_config("does_not_exist")


def _result(rid: str, category: str, passed: bool, **metrics) -> TaskResult:
    return TaskResult(
        id=rid,
        category=category,
        category_name=category,
        title=rid,
        passed=passed,
        status="completed",
        elapsed_ms=int(metrics.pop("elapsed_ms", 100)),
        metrics=metrics,
    )


def test_aggregate_results_and_ablation_analysis():
    results = [
        _result("a", "c1", True, task_input_tokens=100, all_input_tokens=120, output_tokens=10, tool_calls=2, elapsed_ms=100),
        _result("b", "c1", False, task_input_tokens=300, all_input_tokens=320, output_tokens=20, tool_calls=4, tool_errors=1, elapsed_ms=300),
        _result("c", "c2", True, task_input_tokens=200, all_input_tokens=200, output_tokens=30, tool_calls=0, elapsed_ms=200),
    ]
    agg = aggregate_results(results)
    assert agg["total"] == 3 and agg["passed"] == 2 and agg["failed"] == 1
    assert agg["pass_rate"] == 66.67
    assert agg["total_task_input_tokens"] == 600
    assert agg["total_all_input_tokens"] == 640
    assert agg["total_tool_calls"] == 6 and agg["total_tool_errors"] == 1
    assert agg["avg_elapsed_ms"] == 200.0
    assert agg["categories"]["c1"] == {"total": 2, "passed": 1, "pass_rate": 50.0}
    assert agg["categories"]["c2"]["pass_rate"] == 100.0

    aggregates = {
        "full": {"avg_elapsed_ms": 100.0, "total_rolling_summary_count": 2, "total_task_input_tokens": 500, "total_all_input_tokens": 600, "pass_rate": 90.0},
        "serial_tools": {"avg_elapsed_ms": 200.0, "pass_rate": 90.0},
        "no_early_exec": {"avg_elapsed_ms": 125.0, "pass_rate": 80.0},
        "no_microcompact": {"total_rolling_summary_count": 8, "pass_rate": 90.0},
        "no_compaction": {"total_task_input_tokens": 1000, "total_all_input_tokens": 1100, "pass_rate": 70.0},
    }
    analysis = compute_ablation_analysis(aggregates)
    assert analysis["latency_reduction_vs_serial_tools_pct"] == 50.0
    assert analysis["latency_reduction_vs_no_early_exec_pct"] == 20.0
    assert analysis["rolling_summary_reduction_vs_no_microcompact_pct"] == 75.0
    assert analysis["task_input_token_reduction_vs_no_compaction_pct"] == 50.0
    assert analysis["all_input_token_reduction_vs_no_compaction_pct"] == 45.45
    changes = analysis["pass_rate_improvement_vs_ablation_pct"]
    assert changes["no_early_exec"] == 12.5
    assert changes["no_compaction"] == 28.57
    assert changes["serial_tools"] == 0.0


@pytest.mark.asyncio
async def test_runner_executes_task_and_writes_trace(tmp_path: Path):
    dataset = tmp_path / "mini.jsonl"
    task = {
        "id": "mini-1",
        "category": "code_edit",
        "title": "write greeting",
        "prompt": "创建 greeting.txt 写入 hello",
        "files": {"README.md": "demo\n"},
        "script": [
            {"tool_calls": [{"name": "Write", "arguments": {"path": "greeting.txt", "content": "hello\n"}}]},
            {"text": "已创建 greeting.txt，内容为 hello。"},
        ],
        "expectations": {
            "format": {"must_include": ["hello"]},
            "tools": {"required_success_tools": ["Write"]},
            "artifacts": {"greeting.txt": {"contains": ["hello"]}},
            "execution": {"command": ["{python}", "-c", "print(open('greeting.txt', encoding='utf-8').read().strip())"], "stdout_contains": ["hello"]},
        },
    }
    dataset.write_text(json.dumps(task, ensure_ascii=False) + "\n", encoding="utf-8")
    runner = BenchmarkRunner(
        provider="fake", dataset_path=dataset, traces_dir=tmp_path / "traces"
    )
    try:
        result = await runner.run_task(load_tasks(dataset)[0], build_eval_base_config())
    finally:
        await runner.aclose()
    assert result.passed, result.verifiers
    assert result.status == "completed"
    assert all(v["passed"] for v in result.verifiers)
    assert [v["layer"] for v in result.verifiers] == ["format", "tools", "artifacts", "execution"]
    assert result.metrics["tool_calls"] == 1
    assert result.metrics["agent_turns"] == 2
    trace_files = list((tmp_path / "traces").glob("mini-1-*.jsonl"))
    assert len(trace_files) == 1
    assert "run_started" in trace_files[0].read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_runner_reports_verifier_failure(tmp_path: Path):
    dataset = tmp_path / "mini.jsonl"
    task = {
        "id": "mini-2",
        "category": "code_edit",
        "title": "missing artifact",
        "prompt": "什么都不做",
        "script": [{"text": "我没有写文件。"}],
        "expectations": {"artifacts": {"needed.txt": {"contains": ["x"]}}},
    }
    dataset.write_text(json.dumps(task, ensure_ascii=False) + "\n", encoding="utf-8")
    runner = BenchmarkRunner(provider="fake", dataset_path=dataset)
    try:
        result = await runner.run_task(load_tasks(dataset)[0], build_eval_base_config())
    finally:
        await runner.aclose()
    assert not result.passed
    bad_layers = [v["layer"] for v in result.verifiers if not v["passed"]]
    assert bad_layers == ["artifacts"]


def test_cli_eval_parser_exposes_ablation_flags():
    from clausedock.cli.main import build_parser

    args = build_parser().parse_args(
        ["eval", "--mode", "ablation", "--only", "full,serial_tools", "--save-traces", "--keep-workspaces", "--limit", "5"]
    )
    assert args.mode == "ablation"
    assert args.only == "full,serial_tools"
    assert args.save_traces is True
    assert args.keep_workspaces is True
    assert args.limit == 5
    assert sys.executable  # sanity: test interpreter available for execution verifier
