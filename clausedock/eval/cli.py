"""CLI driver for benchmark and ablation runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from .ablation import ABLATION_NAMES, ABLATIONS, SINGLE_ABLATIONS, ablation_config
from .dataset import load_tasks
from .metrics import aggregate_results, compute_ablation_analysis
from .runner import BenchmarkRunner, TaskResult, build_eval_base_config


def _benchmark_markdown(report: dict[str, Any]) -> str:
    agg = report["aggregate"]
    lines = [
        f"# ClaudeDock Benchmark Report ({report['provider']})",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- provider: {report['provider']}" + (f" / model: {report['model']}" if report.get("model") else ""),
        f"- tasks: {agg['total']}",
        f"- pass rate: {agg['pass_rate']}% ({agg['passed']}/{agg['total']})",
        f"- task input tokens: {agg['total_task_input_tokens']} (avg {agg['avg_task_input_tokens']}/task)",
        f"- output tokens: {agg['total_output_tokens']}",
        f"- tool calls: {agg['total_tool_calls']} (errors: {agg['total_tool_errors']})",
        f"- permission denials: {agg['total_permission_denials']}",
        f"- microcompact: {agg['total_microcompact_count']}, rolling summaries: {agg['total_rolling_summary_count']}",
        f"- subagent calls: {agg['total_subagent_calls']}",
        f"- avg turns: {agg['avg_turns']}, avg elapsed: {agg['avg_elapsed_ms']} ms",
        "",
        "## Categories",
        "",
        "| category | passed | total | pass rate |",
        "|---|---:|---:|---:|",
    ]
    for cat, info in agg["categories"].items():
        lines.append(f"| {cat} | {info['passed']} | {info['total']} | {info['pass_rate']}% |")
    failed = [t for t in report["tasks"] if not t["passed"]]
    if failed:
        lines += ["", "## Failed tasks", ""]
        for t in failed:
            reasons = []
            for v in t["verifiers"]:
                if not v["passed"]:
                    reasons.append(f"{v['layer']}: {'; '.join(v['details'])}")
            if t.get("error"):
                reasons.append(t["error"])
            lines.append(f"- `{t['id']}` ({t['category']}): {' | '.join(reasons)}")
    if report["provider"] == "fake":
        lines += [
            "",
            "> Note: offline fake provider dry-run. It validates the harness and verifiers, "
            "but latency/token deltas are not meaningful; run with `--provider anthropic` for real measurements.",
        ]
    return "\n".join(lines) + "\n"


def _ablation_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# ClaudeDock Ablation Report ({report['provider']})",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- tasks per config: {report['task_count']}",
        f"- configurations: {len(report['configs'])} (full + {len([c for c in report['configs'] if c != 'full'])} ablations)",
        "",
        "| config | pass rate | passed/total | avg elapsed ms | task input tokens | all input tokens | tool calls | tool errors | microcompact | rolling summaries |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in report["configs"].items():
        agg = data["aggregate"]
        lines.append(
            f"| {name} | {agg['pass_rate']}% | {agg['passed']}/{agg['total']} | "
            f"{agg['avg_elapsed_ms']} | {agg['total_task_input_tokens']} | "
            f"{agg['total_all_input_tokens']} | {agg['total_tool_calls']} | "
            f"{agg['total_tool_errors']} | {agg['total_microcompact_count']} | "
            f"{agg['total_rolling_summary_count']} |"
        )
    analysis = report.get("analysis", {})
    lines += ["", "## Analysis", ""]
    if analysis:
        for key, value in analysis.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- not enough configurations to compute comparisons")
    if report["provider"] == "fake":
        lines += [
            "",
            "> Note: offline fake provider dry-run. Percentages are computed from the same "
            "harness but are not a substitute for measurements with a real Claude model.",
        ]
    return "\n".join(lines) + "\n"


def _print_benchmark_summary(report: dict[str, Any]) -> None:
    agg = report["aggregate"]
    print(f"[benchmark:{report['provider']}] pass rate {agg['pass_rate']}% ({agg['passed']}/{agg['total']})")
    print(
        f"  task_input_tokens={agg['total_task_input_tokens']} "
        f"output_tokens={agg['total_output_tokens']} "
        f"tool_calls={agg['total_tool_calls']} "
        f"tool_errors={agg['total_tool_errors']} "
        f"avg_elapsed_ms={agg['avg_elapsed_ms']} "
        f"microcompact={agg['total_microcompact_count']} "
        f"rolling_summaries={agg['total_rolling_summary_count']}"
    )
    for cat, info in agg["categories"].items():
        failed = info["total"] - info["passed"]
        mark = "ok" if failed == 0 else f"{failed} failed"
        print(f"  - {cat}: {info['passed']}/{info['total']} ({info['pass_rate']}%) {mark}")


async def run_eval_cli(args: argparse.Namespace) -> int:
    dataset = getattr(args, "dataset", None)
    tasks = load_tasks(dataset)
    limit = int(getattr(args, "limit", 0) or 0)
    if limit > 0:
        tasks = tasks[:limit]
    provider = getattr(args, "provider", "fake")
    if provider not in ("fake", "anthropic"):
        print(f"eval requires --provider fake or anthropic, got {provider}")
        return 2
    output_dir = Path(getattr(args, "output", "eval_results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = output_dir / "traces" if getattr(args, "save_traces", False) else None
    runner = BenchmarkRunner(
        provider=provider,
        model=getattr(args, "model", None),
        dataset_path=dataset,
        keep_workspaces=bool(getattr(args, "keep_workspaces", False)),
        traces_dir=traces_dir,
    )
    base_cfg = build_eval_base_config()
    mode = getattr(args, "mode", "benchmark")
    started = time.time()
    try:
        if provider == "anthropic":
            runner._get_anthropic()  # fail fast with a clear message if no API key
        if mode in ("benchmark", "all"):
            results: list[TaskResult] = await runner.run_all(base_cfg, tasks)
            aggregate = aggregate_results(results)
            report = {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "provider": provider,
                "model": getattr(args, "model", None) or (runner._anthropic.model if runner._anthropic else "fake-scripted"),
                "mode": "benchmark",
                "task_count": len(results),
                "elapsed_seconds": round(time.time() - started, 2),
                "aggregate": aggregate,
                "tasks": [r.to_dict() for r in results],
            }
            json_path = output_dir / f"benchmark_{provider}.json"
            md_path = output_dir / f"benchmark_{provider}.md"
            json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            md_path.write_text(_benchmark_markdown(report), encoding="utf-8")
            _print_benchmark_summary(report)
            print(f"  reports: {json_path} , {md_path}")

        if mode in ("ablation", "all"):
            only = getattr(args, "only", None)
            if only:
                names = [n.strip() for n in only.split(",") if n.strip()]
                unknown = [n for n in names if n not in ABLATIONS]
                if unknown:
                    print(f"unknown ablation configs: {unknown}; available: {ABLATION_NAMES}")
                    return 2
            else:
                names = list(ABLATION_NAMES)
            configs_report: dict[str, Any] = {}
            aggregates: dict[str, Any] = {}
            for name in names:
                cfg = ablation_config(name, base_cfg)
                results = await runner.run_all(cfg, tasks)
                aggregate = aggregate_results(results)
                aggregates[name] = aggregate
                configs_report[name] = {
                    "overrides": ABLATIONS[name],
                    "aggregate": aggregate,
                    "tasks": [r.to_dict() for r in results],
                }
                print(
                    f"[ablation:{name}] pass={aggregate['pass_rate']}% "
                    f"tokens={aggregate['total_task_input_tokens']} "
                    f"elapsed_ms={aggregate['avg_elapsed_ms']} "
                    f"micro={aggregate['total_microcompact_count']} "
                    f"rolling={aggregate['total_rolling_summary_count']}"
                )
            analysis = compute_ablation_analysis(aggregates)
            abl_report = {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "provider": provider,
                "model": getattr(args, "model", None) or (runner._anthropic.model if runner._anthropic else "fake-scripted"),
                "mode": "ablation",
                "task_count": len(tasks),
                "ablation_count": len([n for n in names if n != "full"]),
                "elapsed_seconds": round(time.time() - started, 2),
                "configs": configs_report,
                "analysis": analysis,
            }
            json_path = output_dir / f"ablation_{provider}.json"
            md_path = output_dir / f"ablation_{provider}.md"
            json_path.write_text(json.dumps(abl_report, ensure_ascii=False, indent=2), encoding="utf-8")
            md_path.write_text(_ablation_markdown(abl_report), encoding="utf-8")
            print(f"[ablation] analysis: {json.dumps(analysis, ensure_ascii=False)}")
            print(f"  reports: {json_path} , {md_path}")
        return 0
    finally:
        await runner.aclose()


__all__ = ["run_eval_cli", "SINGLE_ABLATIONS"]
